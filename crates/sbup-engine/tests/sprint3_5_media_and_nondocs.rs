use std::fs::{self, OpenOptions};
use std::io::{Seek, SeekFrom, Write};

use sbup_api::UiPrefs;
use sbup_contracts::BaseCategory;
use sbup_engine::{ExtendedSortOptions, SbupEngine, SortMode, SortPlanOptions};
use sbup_index::IndexLocation;
use sbup_router::MediaSortOptions;

fn build_exif_jpeg_bytes(make: &str, model: &str, dt_original: &str) -> Vec<u8> {
    let mut make_b = make.as_bytes().to_vec();
    make_b.push(0);
    let mut model_b = model.as_bytes().to_vec();
    model_b.push(0);
    let mut dt_b = dt_original.as_bytes().to_vec();
    dt_b.push(0);

    let ifd0_count: u16 = 3;
    let ifd0_offset: u32 = 8;
    let ifd0_size: u32 = 2 + (ifd0_count as u32) * 12 + 4;
    let make_off = ifd0_offset + ifd0_size;
    let model_off = make_off + make_b.len() as u32;
    let sub_ifd_off = model_off + model_b.len() as u32;
    let sub_ifd_size: u32 = 2 + 12 + 4;
    let dt_off = sub_ifd_off + sub_ifd_size;

    let mut tiff = Vec::new();
    tiff.extend_from_slice(b"II");
    tiff.extend_from_slice(&42u16.to_le_bytes());
    tiff.extend_from_slice(&ifd0_offset.to_le_bytes());

    tiff.extend_from_slice(&ifd0_count.to_le_bytes());

    tiff.extend_from_slice(&0x010Fu16.to_le_bytes());
    tiff.extend_from_slice(&2u16.to_le_bytes());
    tiff.extend_from_slice(&(make_b.len() as u32).to_le_bytes());
    tiff.extend_from_slice(&make_off.to_le_bytes());

    tiff.extend_from_slice(&0x0110u16.to_le_bytes());
    tiff.extend_from_slice(&2u16.to_le_bytes());
    tiff.extend_from_slice(&(model_b.len() as u32).to_le_bytes());
    tiff.extend_from_slice(&model_off.to_le_bytes());

    tiff.extend_from_slice(&0x8769u16.to_le_bytes());
    tiff.extend_from_slice(&4u16.to_le_bytes());
    tiff.extend_from_slice(&1u32.to_le_bytes());
    tiff.extend_from_slice(&sub_ifd_off.to_le_bytes());

    tiff.extend_from_slice(&0u32.to_le_bytes());

    tiff.extend_from_slice(&make_b);
    tiff.extend_from_slice(&model_b);

    tiff.extend_from_slice(&1u16.to_le_bytes());
    tiff.extend_from_slice(&0x9003u16.to_le_bytes());
    tiff.extend_from_slice(&2u16.to_le_bytes());
    tiff.extend_from_slice(&(dt_b.len() as u32).to_le_bytes());
    tiff.extend_from_slice(&dt_off.to_le_bytes());
    tiff.extend_from_slice(&0u32.to_le_bytes());

    tiff.extend_from_slice(&dt_b);

    let mut app1 = Vec::new();
    app1.extend_from_slice(b"Exif\0\0");
    app1.extend_from_slice(&tiff);
    let seg_len = (app1.len() + 2) as u16;

    let mut jpg = Vec::new();
    jpg.extend_from_slice(&[0xFF, 0xD8, 0xFF, 0xE1]);
    jpg.extend_from_slice(&seg_len.to_be_bytes());
    jpg.extend_from_slice(&app1);
    jpg.extend_from_slice(&[0xFF, 0xDA, 0x00, 0x08, 0x01, 0x01, 0x00, 0x00, 0x3F, 0x00]);
    jpg.extend_from_slice(&[0x11u8; 64]);
    jpg.extend_from_slice(&[0xFF, 0xD9]);
    jpg
}

fn build_png_header_bytes(width: u32, height: u32) -> Vec<u8> {
    let mut png = Vec::new();
    png.extend_from_slice(b"\x89PNG\r\n\x1a\n");
    png.extend_from_slice(&13u32.to_be_bytes());
    png.extend_from_slice(b"IHDR");
    png.extend_from_slice(&width.to_be_bytes());
    png.extend_from_slice(&height.to_be_bytes());
    png.extend_from_slice(&[8, 2, 0, 0, 0, 0, 0, 0, 0]);
    png
}

#[test]
fn sprint3_5_exif_events_sidecar_lockstep_bundles_and_nondocs() {
    let dir = tempfile::tempdir().expect("tempdir");
    let root = dir.path();

    fs::create_dir_all(root.join("SD_Dump")).expect("sd");
    fs::create_dir_all(root.join("Evening Gala")).expect("album");
    fs::create_dir_all(root.join("Deleted")).expect("del");
    fs::create_dir_all(root.join("My_Rust_Project/src")).expect("repo");
    fs::create_dir_all(root.join("PortableApp")).expect("app");
    fs::create_dir_all(root.join("MC_Pack/resourcepacks")).expect("mc");
    fs::create_dir_all(root.join("WorkshopMod")).expect("wmod");
    fs::create_dir_all(root.join("Photos/2025/2025-10-18_Event_01")).expect("dest");

    fs::write(
        root.join("Photos/2025/2025-10-18_Event_01/DSC0001.jpg"),
        b"occupied_existing",
    )
    .expect("occ");

    let morning_jpg = build_exif_jpeg_bytes("Sony", "ILCE-7M4", "2025:10:18 09:15:00");
    let night_jpg = build_exif_jpeg_bytes("Sony", "ILCE-7M4", "2025:10:18 19:45:00");
    let bad_clock_jpg = build_exif_jpeg_bytes("Canon", "EOS", "2000:01:01 00:00:00");
    fs::write(root.join("SD_Dump/DSC0001.jpg"), &morning_jpg).expect("m_jpg");
    fs::write(root.join("SD_Dump/DSC0001.arw"), &morning_jpg).expect("m_arw");
    fs::write(root.join("SD_Dump/DSC0001.xmp"), b"<x:xmpmeta/>").expect("m_xmp");
    fs::write(root.join("SD_Dump/DSC0002.jpg"), &night_jpg).expect("n_jpg");
    fs::write(root.join("Deleted/IMG_20250901_110000.jpg"), &bad_clock_jpg).expect("bad_clk");

    fs::write(root.join("Evening Gala/shot_a.jpg"), &night_jpg).expect("album_shot");

    fs::write(
        root.join("2025-10-18_screen.png"),
        build_png_header_bytes(1920, 1080),
    )
    .expect("screen");
    fs::write(
        root.join("story-card-2026.png"),
        build_png_header_bytes(1080, 1920),
    )
    .expect("story_graphic");
    fs::write(
        root.join("63.png"),
        build_png_header_bytes(1920, 1080),
    )
    .expect("slide_png");
    fs::write(
        root.join("9f3a1c7b.png"),
        build_png_header_bytes(512, 512),
    )
    .expect("saved");

    fs::write(root.join("backup_bundle.zip"), b"PK\x03\x04zip").expect("zip");
    fs::write(root.join("driver_setup.msi"), b"msi_header").expect("msi");
    fs::write(root.join("interview_clip.mp3"), b"ID3audio").expect("mp3");
    fs::write(root.join("poster_layout.psd"), b"8BPSpsd").expect("psd");
    fs::write(root.join("heading_font.ttf"), b"\x00\x01\x00\x00ttf").expect("ttf");

    fs::write(
        root.join("My_Rust_Project/Cargo.toml"),
        "[package]\nname = \"demo\"\n",
    )
    .expect("cargo");
    fs::write(
        root.join("My_Rust_Project/README.md"),
        "Project documentation that must stay inside its repository folder.",
    )
    .expect("readme");
    fs::write(root.join("PortableApp/tool.exe"), b"MZexe").expect("exe");
    fs::write(root.join("PortableApp/core.dll"), b"MZdll").expect("dll");
    fs::write(
        root.join("PortableApp/LICENSE.txt"),
        "Software license that must stay inside PortableApp.",
    )
    .expect("lic");
    fs::write(
        root.join("MC_Pack/resourcepacks/shader_bundle.zip"),
        b"PK\x03\x04pack",
    )
    .expect("mc_zip");
    fs::write(root.join("WorkshopMod/PreviewImage.png"), build_png_header_bytes(512, 512))
        .expect("wmod_png");
    fs::write(root.join("WorkshopMod/mod_core.dll"), b"MZdll").expect("wmod_dll");

    let eng =
        SbupEngine::open(root, IndexLocation::InsideRoot, UiPrefs::default(), None).expect("open");
    let out = eng
        .propose_extended_sort_plan(
            ".",
            SortPlanOptions {
                create_manifest: true,
                keep_original_names: true,
                stage_review_queue: false,
                csv_out: None,
            },
            ExtendedSortOptions {
                mode: SortMode::All,
                top_level_only: false,
                protect_bundles: true,
                include_code_and_data: false,
                skip_refresh_if_indexed: false,
                media: MediaSortOptions {
                    group_events: true,
                    event_gap_hours: 4,
                    split_raw: false,
                    by_camera: false,
                    preserve_named_albums: true,
                    max_year: 2026,
                },
            },
        )
        .expect("extended sort");

    assert_eq!(out.protected_bundle_count, 4);
    assert!(
        !out.rows
            .iter()
            .any(|r| r.old_path.starts_with("My_Rust_Project/")
                || r.old_path.starts_with("PortableApp/")
                || r.old_path.starts_with("MC_Pack/")
                || r.old_path.starts_with("WorkshopMod/"))
    );

    let find_row = |p: &str| {
        out.rows
            .iter()
            .find(|r| r.old_path == p)
            .unwrap_or_else(|| panic!("missing row for {p}"))
    };

    let r_jpg = find_row("SD_Dump/DSC0001.jpg");
    let r_arw = find_row("SD_Dump/DSC0001.arw");
    let r_xmp = find_row("SD_Dump/DSC0001.xmp");
    assert_eq!(r_jpg.plan.target_folder, "Photos/2025/2025-10-18_Event_01");
    assert_eq!(r_arw.plan.target_folder, "Photos/2025/2025-10-18_Event_01");
    assert_eq!(r_xmp.plan.target_folder, "Photos/2025/2025-10-18_Event_01");
    assert_eq!(r_jpg.plan.suggested_filename, "DSC0001_2.jpg");
    assert_eq!(r_arw.plan.suggested_filename, "DSC0001_2.arw");
    assert_eq!(r_xmp.plan.suggested_filename, "DSC0001_2.xmp");

    let r_night = find_row("SD_Dump/DSC0002.jpg");
    assert_eq!(r_night.plan.target_folder, "Photos/2025/2025-10-18_Event_02");

    let r_album = find_row("Evening Gala/shot_a.jpg");
    assert_eq!(
        r_album.plan.target_folder,
        "Photos/2025/2025-10-18 - Evening Gala"
    );

    let r_bad_clk = find_row("Deleted/IMG_20250901_110000.jpg");
    assert_eq!(r_bad_clk.plan.target_folder, "Photos/2025/2025-09-01_Event_01");

    let r_scr = find_row("2025-10-18_screen.png");
    assert_eq!(r_scr.plan.base_category, BaseCategory::Screenshots);
    assert_eq!(r_scr.plan.target_folder, "Screenshots/2025/2025-10");

    assert_eq!(
        find_row("story-card-2026.png").plan.base_category,
        BaseCategory::SavedImages
    );
    assert_eq!(
        find_row("63.png").plan.base_category,
        BaseCategory::SavedImages
    );

    let r_saved = find_row("9f3a1c7b.png");
    assert_eq!(r_saved.plan.base_category, BaseCategory::SavedImages);

    assert_eq!(find_row("backup_bundle.zip").plan.target_folder, "Archives");
    assert_eq!(find_row("driver_setup.msi").plan.target_folder, "Installers");
    assert_eq!(find_row("interview_clip.mp3").plan.target_folder, "Audio");
    assert_eq!(
        find_row("poster_layout.psd").plan.target_folder,
        "Design_and_3D"
    );
    assert_eq!(find_row("heading_font.ttf").plan.target_folder, "Fonts");

    let manifest = out.manifest.expect("manifest");
    let applied = eng
        .apply_manifest(&manifest.manifest_id, &manifest.manifest_sha256)
        .expect("apply");
    assert!(root.join("Photos/2025/2025-10-18_Event_01/DSC0001_2.arw").is_file());
    assert!(root.join("Photos/2025/2025-10-18_Event_01/DSC0001_2.xmp").is_file());
    assert!(root.join("Installers/driver_setup.msi").is_file());
    assert!(root.join("My_Rust_Project/README.md").is_file());

    eng.undo_transaction(&applied.tx_id).expect("undo");
    assert!(root.join("SD_Dump/DSC0001.arw").is_file());
    assert!(root.join("SD_Dump/DSC0001.xmp").is_file());
    assert!(root.join("driver_setup.msi").is_file());
}

#[test]
fn sprint3_5_large_file_seek_fingerprint_roundtrip_and_toctou_guard() {
    let dir = tempfile::tempdir().expect("tempdir");
    let root = dir.path();
    fs::create_dir_all(root.join("RawVideo")).expect("raw");

    let big_path = root.join("RawVideo/event_4k_clip.mp4");
    let big_len: u64 = 34 * 1024 * 1024;
    {
        let f = fs::File::create(&big_path).expect("create big");
        f.set_len(big_len).expect("set_len");
    }
    {
        let mut f = OpenOptions::new().write(true).open(&big_path).expect("open");
        f.write_all(b"HEAD_MARKER_V1").expect("head");
        f.seek(SeekFrom::Start(big_len / 2)).expect("seek mid");
        f.write_all(b"MID_MARKER_V1").expect("mid");
        f.seek(SeekFrom::Start(big_len - 32)).expect("seek tail");
        f.write_all(b"TAIL_MARKER_V1").expect("tail");
    }

    let eng =
        SbupEngine::open(root, IndexLocation::InsideRoot, UiPrefs::default(), None).expect("open");
    let m1 = eng
        .propose_move_plan("RawVideo/event_4k_clip.mp4", "Videos", "large_video_move")
        .expect("plan1");
    let r1 = eng
        .apply_manifest(&m1.manifest_id, &m1.manifest_sha256)
        .expect("apply1");
    assert!(root.join("Videos/event_4k_clip.mp4").is_file());
    eng.undo_transaction(&r1.tx_id).expect("undo1");
    assert!(big_path.is_file());

    let m2 = eng
        .propose_move_plan("RawVideo/event_4k_clip.mp4", "Videos", "large_video_toctou")
        .expect("plan2");
    {
        let mut f = OpenOptions::new().write(true).open(&big_path).expect("open2");
        f.seek(SeekFrom::Start(big_len / 2)).expect("seek mid2");
        f.write_all(b"TAMPERED_BYTE!").expect("tamper");
    }
    let err = eng
        .apply_manifest(&m2.manifest_id, &m2.manifest_sha256)
        .expect_err("must detect mid-file TOCTOU tamper");
    assert!(err.to_string().contains("toctou_conflict"));
}
