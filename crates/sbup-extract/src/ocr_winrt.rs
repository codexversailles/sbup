use std::fs;
use std::path::Path;

use sbup_api::{ApiError, OcrPageResult, OcrProvider, OcrWordBox};

use crate::normalize_ext;
use crate::office::{extract_docx_embedded_images, extract_pptx_embedded_images};

const MAX_OCR_FILE_BYTES: u64 = 128 * 1024 * 1024;
const OCR_IMAGE_EXTENSIONS: &[&str] = &["png", "jpg", "jpeg", "bmp", "tif", "tiff", "webp"];

pub fn is_ocr_image_extension(ext: &str) -> bool {
    let clean = normalize_ext(ext);
    OCR_IMAGE_EXTENSIONS.contains(&clean.as_str())
}

#[derive(Debug, Clone)]
pub struct WinRtOcrProvider {
    lang_tag: String,
}

#[cfg(windows)]
mod winrt_impl {
    use sbup_api::{ApiError, OcrPageResult, OcrWordBox};
    use windows::Data::Pdf::{PdfDocument, PdfPageRenderOptions};
    use windows::Graphics::Imaging::{
        BitmapAlphaMode, BitmapDecoder, BitmapPixelFormat, SoftwareBitmap,
    };
    use windows::Media::Ocr::OcrEngine;
    use windows::Storage::Streams::{DataWriter, InMemoryRandomAccessStream};

    fn create_engine() -> Result<(OcrEngine, String), ApiError> {
        if let Ok(engine) = OcrEngine::TryCreateFromUserProfileLanguages() {
            let lang = engine
                .RecognizerLanguage()
                .and_then(|l| l.LanguageTag())
                .map(|s| s.to_string_lossy())
                .unwrap_or_else(|_| "en-US".to_string());
            return Ok((engine, lang));
        }
        let langs = OcrEngine::AvailableRecognizerLanguages()
            .map_err(|e| ApiError::Ocr(format!("failed to query Windows OCR languages: {e}")))?;
        let count = langs
            .Size()
            .map_err(|e| ApiError::Ocr(format!("failed to read OCR language count: {e}")))?;
        if count == 0 {
            return Err(ApiError::Ocr(
                "no Windows OCR language packs installed".to_string(),
            ));
        }
        let mut fallback_lang = None;
        for i in 0..count {
            if let Ok(lang) = langs.GetAt(i) {
                let tag = lang
                    .LanguageTag()
                    .map(|s| s.to_string_lossy())
                    .unwrap_or_default();
                if tag.to_ascii_lowercase().starts_with("en") {
                    if let Ok(engine) = OcrEngine::TryCreateFromLanguage(&lang) {
                        return Ok((engine, tag));
                    }
                }
                if fallback_lang.is_none() {
                    fallback_lang = Some((lang, tag));
                }
            }
        }
        if let Some((lang, tag)) = fallback_lang {
            let engine = OcrEngine::TryCreateFromLanguage(&lang)
                .map_err(|e| ApiError::Ocr(format!("failed to create OCR engine: {e}")))?;
            return Ok((engine, tag));
        }
        Err(ApiError::Ocr(
            "unable to initialize Windows.Media.Ocr engine".to_string(),
        ))
    }

    pub fn probe_language() -> Result<String, ApiError> {
        let (_, lang) = create_engine()?;
        Ok(lang)
    }

    fn bytes_to_stream(bytes: &[u8]) -> Result<InMemoryRandomAccessStream, ApiError> {
        let stream = InMemoryRandomAccessStream::new()
            .map_err(|e| ApiError::Ocr(format!("InMemoryRandomAccessStream failed: {e}")))?;
        let writer = DataWriter::CreateDataWriter(&stream)
            .map_err(|e| ApiError::Ocr(format!("CreateDataWriter failed: {e}")))?;
        writer
            .WriteBytes(bytes)
            .map_err(|e| ApiError::Ocr(format!("WriteBytes failed: {e}")))?;
        writer
            .StoreAsync()
            .map_err(|e| ApiError::Ocr(format!("StoreAsync failed: {e}")))?
            .join()
            .map_err(|e| ApiError::Ocr(format!("StoreAsync join failed: {e}")))?;
        writer
            .FlushAsync()
            .map_err(|e| ApiError::Ocr(format!("FlushAsync failed: {e}")))?
            .join()
            .map_err(|e| ApiError::Ocr(format!("FlushAsync join failed: {e}")))?;
        let _ = writer.DetachStream();
        stream
            .Seek(0)
            .map_err(|e| ApiError::Ocr(format!("stream seek failed: {e}")))?;
        Ok(stream)
    }

    fn recognize_bitmap(
        engine: &OcrEngine,
        lang: &str,
        bitmap: &SoftwareBitmap,
    ) -> Result<OcrPageResult, ApiError> {
        let usable = match bitmap.BitmapPixelFormat() {
            Ok(BitmapPixelFormat::Bgra8) | Ok(BitmapPixelFormat::Gray8) => bitmap.clone(),
            _ => SoftwareBitmap::ConvertWithAlpha(
                bitmap,
                BitmapPixelFormat::Bgra8,
                BitmapAlphaMode::Premultiplied,
            )
            .map_err(|e| ApiError::Ocr(format!("SoftwareBitmap convert failed: {e}")))?,
        };
        let width = usable
            .PixelWidth()
            .map_err(|e| ApiError::Ocr(format!("PixelWidth failed: {e}")))?
            .max(1) as f32;
        let height = usable
            .PixelHeight()
            .map_err(|e| ApiError::Ocr(format!("PixelHeight failed: {e}")))?
            .max(1) as f32;

        let res = engine
            .RecognizeAsync(&usable)
            .map_err(|e| ApiError::Ocr(format!("RecognizeAsync failed: {e}")))?
            .join()
            .map_err(|e| ApiError::Ocr(format!("RecognizeAsync join failed: {e}")))?;

        let lines_view = res
            .Lines()
            .map_err(|e| ApiError::Ocr(format!("OcrResult::Lines failed: {e}")))?;
        let line_count = lines_view.Size().unwrap_or(0);
        let mut line_texts: Vec<String> = Vec::with_capacity(line_count as usize);
        let mut boxes: Vec<OcrWordBox> = Vec::new();

        for li in 0..line_count {
            let Ok(line) = lines_view.GetAt(li) else {
                continue;
            };
            if let Ok(lt) = line.Text() {
                let s = lt.to_string_lossy();
                if !s.trim().is_empty() {
                    line_texts.push(s);
                }
            }
            if let Ok(words_view) = line.Words() {
                let wc = words_view.Size().unwrap_or(0);
                for wi in 0..wc {
                    let Ok(word) = words_view.GetAt(wi) else {
                        continue;
                    };
                    let txt = word
                        .Text()
                        .map(|t| t.to_string_lossy())
                        .unwrap_or_default();
                    if txt.trim().is_empty() {
                        continue;
                    }
                    if let Ok(rect) = word.BoundingRect() {
                        boxes.push(OcrWordBox {
                            text: txt,
                            x: (rect.X / width).clamp(0.0, 1.0),
                            y: (rect.Y / height).clamp(0.0, 1.0),
                            w: (rect.Width / width).clamp(0.0, 1.0),
                            h: (rect.Height / height).clamp(0.0, 1.0),
                        });
                    }
                }
            }
        }

        let text = if line_texts.is_empty() {
            res.Text()
                .map(|t| t.to_string_lossy())
                .unwrap_or_default()
        } else {
            line_texts.join("\n")
        };

        Ok(OcrPageResult {
            text,
            boxes,
            lang: lang.to_string(),
        })
    }

    pub fn recognize_rgba8(
        rgba: &[u8],
        width: u32,
        height: u32,
    ) -> Result<OcrPageResult, ApiError> {
        let expected = (width as usize)
            .saturating_mul(height as usize)
            .saturating_mul(4);
        if width == 0 || height == 0 || rgba.len() != expected {
            return Err(ApiError::Ocr(format!(
                "invalid RGBA8 dimensions {width}x{height} for {} bytes",
                rgba.len()
            )));
        }
        let (engine, lang) = create_engine()?;
        let writer = DataWriter::new()
            .map_err(|e| ApiError::Ocr(format!("DataWriter::new failed: {e}")))?;
        writer
            .WriteBytes(rgba)
            .map_err(|e| ApiError::Ocr(format!("WriteBytes failed: {e}")))?;
        let buf = writer
            .DetachBuffer()
            .map_err(|e| ApiError::Ocr(format!("DetachBuffer failed: {e}")))?;
        let sb = SoftwareBitmap::CreateCopyWithAlphaFromBuffer(
            &buf,
            BitmapPixelFormat::Rgba8,
            width as i32,
            height as i32,
            BitmapAlphaMode::Premultiplied,
        )
        .map_err(|e| ApiError::Ocr(format!("CreateCopyWithAlphaFromBuffer failed: {e}")))?;
        recognize_bitmap(&engine, &lang, &sb)
    }

    pub fn recognize_image_bytes(bytes: &[u8]) -> Result<OcrPageResult, ApiError> {
        if bytes.len() < 16 {
            return Err(ApiError::Ocr("empty or truncated image payload".to_string()));
        }
        let looks_like_known_image = bytes.starts_with(&[0xFF, 0xD8])
            || bytes.starts_with(&[0x89, b'P', b'N', b'G'])
            || bytes.starts_with(b"BM")
            || bytes.starts_with(b"II*\0")
            || bytes.starts_with(b"MM\0*")
            || (bytes.starts_with(b"RIFF") && bytes.get(8..12) == Some(b"WEBP"));
        if !looks_like_known_image {
            return Err(ApiError::Ocr("invalid or unsupported image header".to_string()));
        }
        let (engine, lang) = create_engine()?;
        let stream = bytes_to_stream(bytes)?;
        let decoder = BitmapDecoder::CreateAsync(&stream)
            .map_err(|e| ApiError::Ocr(format!("BitmapDecoder::CreateAsync failed: {e}")))?
            .join()
            .map_err(|e| ApiError::Ocr(format!("BitmapDecoder join failed: {e}")))?;
        let bitmap = decoder
            .GetSoftwareBitmapAsync()
            .map_err(|e| ApiError::Ocr(format!("GetSoftwareBitmapAsync failed: {e}")))?
            .join()
            .map_err(|e| ApiError::Ocr(format!("GetSoftwareBitmapAsync join failed: {e}")))?;
        recognize_bitmap(&engine, &lang, &bitmap)
    }

    pub fn recognize_pdf_bytes(
        bytes: &[u8],
        max_pages: usize,
    ) -> Result<Vec<OcrPageResult>, ApiError> {
        if bytes.is_empty() {
            return Err(ApiError::Ocr("empty PDF payload".to_string()));
        }
        let (engine, lang) = create_engine()?;
        let stream = bytes_to_stream(bytes)?;
        let pdf = PdfDocument::LoadFromStreamAsync(&stream)
            .map_err(|e| ApiError::Ocr(format!("PdfDocument::LoadFromStreamAsync failed: {e}")))?
            .join()
            .map_err(|e| ApiError::Ocr(format!("PdfDocument load failed: {e}")))?;
        let total = pdf
            .PageCount()
            .map_err(|e| ApiError::Ocr(format!("PageCount failed: {e}")))?
            as usize;
        let cap = total.min(max_pages.clamp(1, 20));
        let mut results = Vec::with_capacity(cap);

        for page_idx in 0..cap {
            let page = pdf
                .GetPage(page_idx as u32)
                .map_err(|e| ApiError::Ocr(format!("GetPage({page_idx}) failed: {e}")))?;
            let sz = page
                .Size()
                .map_err(|e| ApiError::Ocr(format!("PdfPage::Size failed: {e}")))?;
            let target_w = ((sz.Width * 2.0).round() as u32).clamp(1000, 2000);
            let opts = PdfPageRenderOptions::new()
                .map_err(|e| ApiError::Ocr(format!("PdfPageRenderOptions::new failed: {e}")))?;
            opts.SetDestinationWidth(target_w)
                .map_err(|e| ApiError::Ocr(format!("SetDestinationWidth failed: {e}")))?;

            let out_stream = InMemoryRandomAccessStream::new()
                .map_err(|e| ApiError::Ocr(format!("PDF render stream failed: {e}")))?;
            page.RenderWithOptionsToStreamAsync(&out_stream, &opts)
                .map_err(|e| ApiError::Ocr(format!("RenderWithOptionsToStreamAsync failed: {e}")))?
                .join()
                .map_err(|e| ApiError::Ocr(format!("PDF page render join failed: {e}")))?;
            out_stream
                .Seek(0)
                .map_err(|e| ApiError::Ocr(format!("render stream seek failed: {e}")))?;

            let decoder = BitmapDecoder::CreateAsync(&out_stream)
                .map_err(|e| ApiError::Ocr(format!("PDF bitmap decoder failed: {e}")))?
                .join()
                .map_err(|e| ApiError::Ocr(format!("PDF bitmap decoder join failed: {e}")))?;
            let bitmap = decoder
                .GetSoftwareBitmapAsync()
                .map_err(|e| ApiError::Ocr(format!("PDF GetSoftwareBitmapAsync failed: {e}")))?
                .join()
                .map_err(|e| ApiError::Ocr(format!("PDF bitmap join failed: {e}")))?;
            let page_res = recognize_bitmap(&engine, &lang, &bitmap)?;
            results.push(page_res);
        }

        Ok(results)
    }
}

impl WinRtOcrProvider {
    pub fn new() -> Result<Self, ApiError> {
        #[cfg(windows)]
        {
            let lang_tag = winrt_impl::probe_language()?;
            Ok(Self { lang_tag })
        }
        #[cfg(not(windows))]
        {
            Err(ApiError::Ocr(
                "Windows.Media.Ocr is only available on Windows".to_string(),
            ))
        }
    }

    pub fn language_tag(&self) -> &str {
        &self.lang_tag
    }

    pub fn recognize_image_bytes(&self, bytes: &[u8]) -> Result<OcrPageResult, ApiError> {
        #[cfg(windows)]
        {
            winrt_impl::recognize_image_bytes(bytes)
        }
        #[cfg(not(windows))]
        {
            let _ = bytes;
            Err(ApiError::Ocr(
                "Windows.Media.Ocr is only available on Windows".to_string(),
            ))
        }
    }

    pub fn recognize_pdf_bytes(
        &self,
        bytes: &[u8],
        max_pages: usize,
    ) -> Result<Vec<OcrPageResult>, ApiError> {
        #[cfg(windows)]
        {
            winrt_impl::recognize_pdf_bytes(bytes, max_pages)
        }
        #[cfg(not(windows))]
        {
            let _ = (bytes, max_pages);
            Err(ApiError::Ocr(
                "Windows.Media.Ocr is only available on Windows".to_string(),
            ))
        }
    }

    pub fn ocr_file_pages(
        &self,
        abs_path: &Path,
        max_pages: usize,
    ) -> Result<Vec<OcrPageResult>, ApiError> {
        let meta = fs::metadata(abs_path)
            .map_err(|e| ApiError::Ocr(format!("failed to stat OCR target: {e}")))?;
        if meta.len() == 0 {
            return Ok(Vec::new());
        }
        if meta.len() > MAX_OCR_FILE_BYTES {
            return Err(ApiError::Ocr(format!(
                "file size ({:.1} MB) exceeds max OCR limit ({} MB)",
                meta.len() as f64 / (1024.0 * 1024.0),
                MAX_OCR_FILE_BYTES / (1024 * 1024)
            )));
        }
        let ext = abs_path
            .extension()
            .and_then(|e| e.to_str())
            .map(normalize_ext)
            .unwrap_or_default();
        let bytes = fs::read(abs_path)
            .map_err(|e| ApiError::Ocr(format!("failed to read OCR target: {e}")))?;

        if is_ocr_image_extension(&ext) {
            return Ok(vec![self.recognize_image_bytes(&bytes)?]);
        }
        if ext == "pdf" {
            return self.recognize_pdf_bytes(&bytes, max_pages);
        }
        if ext == "docx" {
            let imgs = extract_docx_embedded_images(&bytes, max_pages.clamp(1, 4));
            let mut out = Vec::new();
            for img in imgs {
                if let Ok(res) = self.recognize_image_bytes(&img) {
                    if !res.text.trim().is_empty() {
                        out.push(res);
                    }
                }
            }
            return Ok(out);
        }
        if ext == "pptx" {
            let imgs = extract_pptx_embedded_images(&bytes, max_pages.clamp(1, 4));
            let mut out = Vec::new();
            for img in imgs {
                if let Ok(res) = self.recognize_image_bytes(&img) {
                    if !res.text.trim().is_empty() {
                        out.push(res);
                    }
                }
            }
            return Ok(out);
        }
        Ok(Vec::new())
    }
}

impl OcrProvider for WinRtOcrProvider {
    fn provider_name(&self) -> &'static str {
        "windows_media_ocr"
    }

    fn recognize_rgba8(
        &self,
        rgba: &[u8],
        width: u32,
        height: u32,
    ) -> Result<OcrPageResult, ApiError> {
        #[cfg(windows)]
        {
            winrt_impl::recognize_rgba8(rgba, width, height)
        }
        #[cfg(not(windows))]
        {
            let _ = (rgba, width, height);
            Err(ApiError::Ocr(
                "Windows.Media.Ocr is only available on Windows".to_string(),
            ))
        }
    }
}

pub fn merge_ocr_pages(pages: &[OcrPageResult]) -> (String, Vec<OcrWordBox>) {
    let joined = pages
        .iter()
        .map(|p| p.text.trim())
        .filter(|t| !t.is_empty())
        .collect::<Vec<_>>()
        .join("\n\n");
    let first_boxes = pages
        .iter()
        .find(|p| !p.boxes.is_empty())
        .map(|p| p.boxes.clone())
        .unwrap_or_default();
    (joined, first_boxes)
}
