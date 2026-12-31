use std::time::Instant;

use sbup_ntfs::{
    MFT_HELPER_VERSION, MftRequest, MftResponse, RawMftRecord, build_pipe_sddl_for_user_sid,
    reconstruct_relative_paths,
};

#[cfg(windows)]
fn current_token_user_sid() -> Option<String> {
    use std::ffi::c_void;
    use windows::Win32::Foundation::{CloseHandle, HANDLE, HLOCAL, LocalFree};
    use windows::Win32::Security::Authorization::ConvertSidToStringSidW;
    use windows::Win32::Security::{GetTokenInformation, TOKEN_QUERY, TOKEN_USER, TokenUser};
    use windows::Win32::System::Threading::{GetCurrentProcess, OpenProcessToken};
    use windows::core::PWSTR;

    unsafe {
        let mut token = HANDLE::default();
        if OpenProcessToken(GetCurrentProcess(), TOKEN_QUERY, &mut token).is_err() {
            return None;
        }
        let mut needed = 0u32;
        let _ = GetTokenInformation(token, TokenUser, None, 0, &mut needed);
        if needed == 0 {
            let _ = CloseHandle(token);
            return None;
        }
        let mut buf = vec![0u8; needed as usize];
        let ok = GetTokenInformation(
            token,
            TokenUser,
            Some(buf.as_mut_ptr().cast::<c_void>()),
            needed,
            &mut needed,
        );
        let _ = CloseHandle(token);
        if ok.is_err() {
            return None;
        }
        let user = &*(buf.as_ptr() as *const TOKEN_USER);
        let mut sid_pwstr = PWSTR::null();
        if ConvertSidToStringSidW(user.User.Sid, &mut sid_pwstr).is_err() || sid_pwstr.is_null() {
            return None;
        }
        let sid = sid_pwstr.to_string().ok();
        let _ = LocalFree(Some(HLOCAL(sid_pwstr.0.cast::<c_void>())));
        sid
    }
}

#[cfg(not(windows))]
fn current_token_user_sid() -> Option<String> {
    None
}

#[cfg(windows)]
pub fn verify_read_only_pipe_sddl() -> Result<(), String> {
    use std::ffi::OsStr;
    use std::os::windows::ffi::OsStrExt;
    use windows::Win32::Foundation::{HLOCAL, LocalFree};
    use windows::Win32::Security::Authorization::{
        ConvertStringSecurityDescriptorToSecurityDescriptorW, SDDL_REVISION_1,
    };
    use windows::Win32::Security::PSECURITY_DESCRIPTOR;
    use windows::core::PCWSTR;

    let sddl = build_pipe_sddl_for_user_sid(current_token_user_sid().as_deref());
    let wide: Vec<u16> = OsStr::new(&sddl)
        .encode_wide()
        .chain(std::iter::once(0))
        .collect();
    let mut sd = PSECURITY_DESCRIPTOR::default();
    unsafe {
        ConvertStringSecurityDescriptorToSecurityDescriptorW(
            PCWSTR(wide.as_ptr()),
            SDDL_REVISION_1,
            &mut sd,
            None,
        )
        .map_err(|e| format!("SDDL conversion failed: {e}"))?;
        let _ = LocalFree(Some(HLOCAL(sd.0)));
    }
    Ok(())
}

#[cfg(not(windows))]
pub fn verify_read_only_pipe_sddl() -> Result<(), String> {
    Ok(())
}

#[cfg(windows)]
fn query_volume_serial_letter(drive_letter: char) -> u64 {
    use std::ffi::OsStr;
    use std::os::windows::ffi::OsStrExt;
    use windows::Win32::Storage::FileSystem::GetVolumeInformationW;
    use windows::core::PCWSTR;

    let root_str = format!("{}:\\", drive_letter.to_ascii_uppercase());
    let wide: Vec<u16> = OsStr::new(&root_str)
        .encode_wide()
        .chain(std::iter::once(0))
        .collect();
    let mut serial = 0u32;
    let ok = unsafe {
        GetVolumeInformationW(
            PCWSTR(wide.as_ptr()),
            None,
            Some(&mut serial),
            None,
            None,
            None,
        )
    };
    if ok.is_ok() { serial as u64 } else { 0 }
}

#[cfg(windows)]
fn open_volume_read_only(drive_letter: char) -> Result<windows::Win32::Foundation::HANDLE, String> {
    use std::ffi::OsStr;
    use std::os::windows::ffi::OsStrExt;
    use windows::Win32::Foundation::GENERIC_READ;
    use windows::Win32::Storage::FileSystem::{
        CreateFileW, FILE_FLAG_BACKUP_SEMANTICS, FILE_SHARE_DELETE, FILE_SHARE_READ,
        FILE_SHARE_WRITE, OPEN_EXISTING,
    };
    use windows::core::PCWSTR;

    let drive = drive_letter.to_ascii_uppercase();
    if !drive.is_ascii_alphabetic() {
        return Err(format!("invalid drive letter: {drive_letter:?}"));
    }
    let vol_path = format!(r"\\.\{drive}:");
    let wide: Vec<u16> = OsStr::new(&vol_path)
        .encode_wide()
        .chain(std::iter::once(0))
        .collect();
    unsafe {
        CreateFileW(
            PCWSTR(wide.as_ptr()),
            GENERIC_READ.0,
            FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE,
            None,
            OPEN_EXISTING,
            FILE_FLAG_BACKUP_SEMANTICS,
            None,
        )
        .map_err(|e| format!("failed to open volume {vol_path} read-only (elevation required): {e}"))
    }
}

#[cfg(windows)]
fn enum_ntfs_volume(drive_letter: char, root_subpath: &str) -> MftResponse {
    use std::ffi::c_void;
    use std::mem::size_of;
    use windows::Win32::Foundation::CloseHandle;
    use windows::Win32::Storage::FileSystem::{
        FILE_ATTRIBUTE_DIRECTORY, FILE_ATTRIBUTE_REPARSE_POINT,
    };
    use windows::Win32::System::IO::DeviceIoControl;
    use windows::Win32::System::Ioctl::{
        FSCTL_ENUM_USN_DATA, FSCTL_QUERY_USN_JOURNAL, MFT_ENUM_DATA_V0, USN_JOURNAL_DATA_V0,
        USN_RECORD_V2,
    };

    let t0 = Instant::now();
    let handle = match open_volume_read_only(drive_letter) {
        Ok(h) => h,
        Err(msg) => {
            return MftResponse::Error {
                code: "volume_open_failed".to_string(),
                message: msg,
            };
        }
    };

    let mut journal = USN_JOURNAL_DATA_V0::default();
    let mut bytes_ret = 0u32;
    let q_res = unsafe {
        DeviceIoControl(
            handle,
            FSCTL_QUERY_USN_JOURNAL,
            None,
            0,
            Some((&mut journal as *mut USN_JOURNAL_DATA_V0).cast::<c_void>()),
            size_of::<USN_JOURNAL_DATA_V0>() as u32,
            Some(&mut bytes_ret),
            None,
        )
    };
    if let Err(e) = q_res {
        let _ = unsafe { CloseHandle(handle) };
        return MftResponse::Error {
            code: "usn_journal_unavailable".to_string(),
            message: format!("FSCTL_QUERY_USN_JOURNAL failed: {e}"),
        };
    }

    let mut enum_data = MFT_ENUM_DATA_V0 {
        StartFileReferenceNumber: 0,
        LowUsn: 0,
        HighUsn: journal.NextUsn,
    };
    let mut buf = vec![0u8; 1024 * 1024];
    let mut raw_records: Vec<RawMftRecord> = Vec::new();

    loop {
        let mut returned = 0u32;
        let ok = unsafe {
            DeviceIoControl(
                handle,
                FSCTL_ENUM_USN_DATA,
                Some((&enum_data as *const MFT_ENUM_DATA_V0).cast::<c_void>()),
                size_of::<MFT_ENUM_DATA_V0>() as u32,
                Some(buf.as_mut_ptr().cast::<c_void>()),
                buf.len() as u32,
                Some(&mut returned),
                None,
            )
        };
        if ok.is_err() || returned <= 8 {
            break;
        }
        let next_ref = u64::from_le_bytes(buf[0..8].try_into().unwrap_or([0; 8]));
        let mut offset = 8usize;
        let limit = returned as usize;
        while offset + size_of::<USN_RECORD_V2>() <= limit {
            let rec_len = u32::from_le_bytes(
                buf[offset..offset + 4].try_into().unwrap_or([0; 4]),
            ) as usize;
            if rec_len == 0 || offset + rec_len > limit {
                break;
            }
            let major = u16::from_le_bytes(
                buf[offset + 4..offset + 6].try_into().unwrap_or([0; 2]),
            );
            if major == 2 {
                let rec = unsafe { &*(buf.as_ptr().add(offset) as *const USN_RECORD_V2) };
                let name_off = offset + rec.FileNameOffset as usize;
                let name_bytes = rec.FileNameLength as usize;
                if name_off + name_bytes <= offset + rec_len && name_bytes % 2 == 0 {
                    let units: Vec<u16> = buf[name_off..name_off + name_bytes]
                        .chunks_exact(2)
                        .map(|c| u16::from_le_bytes([c[0], c[1]]))
                        .collect();
                    let name = String::from_utf16_lossy(&units);
                    let attrs = rec.FileAttributes;
                    raw_records.push(RawMftRecord {
                        file_id: rec.FileReferenceNumber & 0x0000_FFFF_FFFF_FFFF,
                        parent_id: rec.ParentFileReferenceNumber & 0x0000_FFFF_FFFF_FFFF,
                        name,
                        is_dir: (attrs & FILE_ATTRIBUTE_DIRECTORY.0) != 0,
                        is_reparse_point: (attrs & FILE_ATTRIBUTE_REPARSE_POINT.0) != 0,
                        size_bytes: 0,
                        mtime_ns: 0,
                    });
                }
            }
            offset += rec_len;
        }
        enum_data.StartFileReferenceNumber = next_ref;
    }

    let _ = unsafe { CloseHandle(handle) };
    let serial = query_volume_serial_letter(drive_letter);
    let (entries, _) = reconstruct_relative_paths(&raw_records, root_subpath);

    MftResponse::VolumeSnapshot {
        volume_serial: serial,
        usn_journal_id: journal.UsnJournalID,
        next_usn: journal.NextUsn,
        entries,
        elapsed_ms: t0.elapsed().as_secs_f64() * 1000.0,
    }
}

#[cfg(windows)]
fn read_usn_delta(
    drive_letter: char,
    usn_journal_id: u64,
    start_usn: i64,
    _root_subpath: &str,
) -> MftResponse {
    use std::ffi::c_void;
    use std::mem::size_of;
    use windows::Win32::Foundation::CloseHandle;
    use windows::Win32::Storage::FileSystem::FILE_ATTRIBUTE_REPARSE_POINT;
    use windows::Win32::System::IO::DeviceIoControl;
    use windows::Win32::System::Ioctl::{
        FSCTL_QUERY_USN_JOURNAL, FSCTL_READ_USN_JOURNAL, READ_USN_JOURNAL_DATA_V0,
        USN_JOURNAL_DATA_V0, USN_REASON_FILE_DELETE, USN_REASON_RENAME_OLD_NAME, USN_RECORD_V2,
    };

    let t0 = Instant::now();
    let handle = match open_volume_read_only(drive_letter) {
        Ok(h) => h,
        Err(msg) => {
            return MftResponse::Error {
                code: "volume_open_failed".to_string(),
                message: msg,
            };
        }
    };

    let mut journal = USN_JOURNAL_DATA_V0::default();
    let mut bytes_ret = 0u32;
    if let Err(e) = unsafe {
        DeviceIoControl(
            handle,
            FSCTL_QUERY_USN_JOURNAL,
            None,
            0,
            Some((&mut journal as *mut USN_JOURNAL_DATA_V0).cast::<c_void>()),
            size_of::<USN_JOURNAL_DATA_V0>() as u32,
            Some(&mut bytes_ret),
            None,
        )
    } {
        let _ = unsafe { CloseHandle(handle) };
        return MftResponse::Error {
            code: "usn_journal_unavailable".to_string(),
            message: format!("FSCTL_QUERY_USN_JOURNAL failed: {e}"),
        };
    }

    if journal.UsnJournalID != usn_journal_id || start_usn < journal.FirstUsn {
        let _ = unsafe { CloseHandle(handle) };
        return MftResponse::RescanRequired {
            reason: "USN journal ID changed or start_usn predates journal window".to_string(),
        };
    }

    let mut read_data = READ_USN_JOURNAL_DATA_V0 {
        StartUsn: start_usn,
        ReasonMask: u32::MAX,
        ReturnOnlyOnClose: 0,
        Timeout: 0,
        BytesToWaitFor: 0,
        UsnJournalID: usn_journal_id,
    };
    let mut buf = vec![0u8; 1024 * 1024];
    let mut items = Vec::new();
    let mut latest_usn = start_usn;

    loop {
        let mut returned = 0u32;
        let ok = unsafe {
            DeviceIoControl(
                handle,
                FSCTL_READ_USN_JOURNAL,
                Some((&read_data as *const READ_USN_JOURNAL_DATA_V0).cast::<c_void>()),
                size_of::<READ_USN_JOURNAL_DATA_V0>() as u32,
                Some(buf.as_mut_ptr().cast::<c_void>()),
                buf.len() as u32,
                Some(&mut returned),
                None,
            )
        };
        if ok.is_err() || returned <= 8 {
            break;
        }
        latest_usn = i64::from_le_bytes(buf[0..8].try_into().unwrap_or([0; 8]));
        let mut offset = 8usize;
        let limit = returned as usize;
        while offset + size_of::<USN_RECORD_V2>() <= limit {
            let rec_len = u32::from_le_bytes(
                buf[offset..offset + 4].try_into().unwrap_or([0; 4]),
            ) as usize;
            if rec_len == 0 || offset + rec_len > limit {
                break;
            }
            let major = u16::from_le_bytes(
                buf[offset + 4..offset + 6].try_into().unwrap_or([0; 2]),
            );
            if major == 2 {
                let rec = unsafe { &*(buf.as_ptr().add(offset) as *const USN_RECORD_V2) };
                let deleted =
                    (rec.Reason & (USN_REASON_FILE_DELETE | USN_REASON_RENAME_OLD_NAME)) != 0;
                items.push(sbup_ntfs::MftDeltaItem {
                    mft_file_id: rec.FileReferenceNumber & 0x0000_FFFF_FFFF_FFFF,
                    parent_file_id: rec.ParentFileReferenceNumber & 0x0000_FFFF_FFFF_FFFF,
                    rel_path: None,
                    ext: String::new(),
                    size_bytes: 0,
                    mtime_ns: 0,
                    deleted,
                    is_reparse_point: (rec.FileAttributes & FILE_ATTRIBUTE_REPARSE_POINT.0) != 0,
                });
            }
            offset += rec_len;
        }
        if latest_usn <= read_data.StartUsn || latest_usn >= journal.NextUsn {
            break;
        }
        read_data.StartUsn = latest_usn;
    }

    let _ = unsafe { CloseHandle(handle) };
    let serial = query_volume_serial_letter(drive_letter);

    MftResponse::UsnDelta {
        volume_serial: serial,
        usn_journal_id: journal.UsnJournalID,
        next_usn: latest_usn.max(journal.NextUsn),
        items,
        elapsed_ms: t0.elapsed().as_secs_f64() * 1000.0,
    }
}

pub fn handle_request(req: MftRequest) -> MftResponse {
    match req {
        MftRequest::Ping => MftResponse::Pong {
            version: MFT_HELPER_VERSION.to_string(),
            read_only: true,
        },
        MftRequest::EnumVolume {
            drive_letter,
            root_subpath,
        } => {
            #[cfg(windows)]
            {
                enum_ntfs_volume(drive_letter, &root_subpath)
            }
            #[cfg(not(windows))]
            {
                let _ = (drive_letter, root_subpath);
                MftResponse::Error {
                    code: "unsupported_os".to_string(),
                    message: "NTFS MFT helper is Windows-only".to_string(),
                }
            }
        }
        MftRequest::ReadUsnDelta {
            drive_letter,
            usn_journal_id,
            start_usn,
            root_subpath,
        } => {
            #[cfg(windows)]
            {
                read_usn_delta(drive_letter, usn_journal_id, start_usn, &root_subpath)
            }
            #[cfg(not(windows))]
            {
                let _ = (drive_letter, usn_journal_id, start_usn, root_subpath);
                MftResponse::Error {
                    code: "unsupported_os".to_string(),
                    message: "NTFS USN delta is Windows-only".to_string(),
                }
            }
        }
    }
}

#[cfg(windows)]
fn write_all_pipe(pipe: windows::Win32::Foundation::HANDLE, data: &[u8]) -> Result<(), String> {
    use windows::Win32::Storage::FileSystem::WriteFile;

    let mut written_total = 0usize;
    while written_total < data.len() {
        let end = (written_total + 65536).min(data.len());
        let mut chunk_written = 0u32;
        unsafe {
            WriteFile(
                pipe,
                Some(&data[written_total..end]),
                Some(&mut chunk_written),
                None,
            )
            .map_err(|e| format!("pipe write failed: {e}"))?;
        }
        if chunk_written == 0 {
            return Err("pipe write stalled with 0 bytes".to_string());
        }
        written_total += chunk_written as usize;
    }
    Ok(())
}

#[cfg(windows)]
pub fn serve_named_pipe(pipe_name: &str) -> Result<(), String> {
    serve_named_pipe_with_limit(pipe_name, None, handle_request)
}

#[cfg(windows)]
fn serve_named_pipe_with_limit<F>(
    pipe_name: &str,
    max_requests: Option<usize>,
    mut handler: F,
) -> Result<(), String>
where
    F: FnMut(MftRequest) -> MftResponse,
{
    use std::ffi::OsStr;
    use std::mem::size_of;
    use std::os::windows::ffi::OsStrExt;
    use windows::Win32::Foundation::{CloseHandle, ERROR_PIPE_CONNECTED, HLOCAL, LocalFree};
    use windows::Win32::Security::Authorization::{
        ConvertStringSecurityDescriptorToSecurityDescriptorW, SDDL_REVISION_1,
    };
    use windows::Win32::Security::{PSECURITY_DESCRIPTOR, SECURITY_ATTRIBUTES};
    use windows::Win32::Storage::FileSystem::{FlushFileBuffers, PIPE_ACCESS_DUPLEX, ReadFile};
    use windows::Win32::System::Pipes::{
        ConnectNamedPipe, CreateNamedPipeW, DisconnectNamedPipe, PIPE_READMODE_BYTE,
        PIPE_REJECT_REMOTE_CLIENTS, PIPE_TYPE_BYTE, PIPE_WAIT,
    };
    use windows::core::PCWSTR;

    let pipe_wide: Vec<u16> = OsStr::new(pipe_name)
        .encode_wide()
        .chain(std::iter::once(0))
        .collect();
    let sddl = build_pipe_sddl_for_user_sid(current_token_user_sid().as_deref());
    let sddl_wide: Vec<u16> = OsStr::new(&sddl)
        .encode_wide()
        .chain(std::iter::once(0))
        .collect();

    let mut sd = PSECURITY_DESCRIPTOR::default();
    unsafe {
        ConvertStringSecurityDescriptorToSecurityDescriptorW(
            PCWSTR(sddl_wide.as_ptr()),
            SDDL_REVISION_1,
            &mut sd,
            None,
        )
        .map_err(|e| format!("SDDL failed: {e}"))?;
    }
    let sa = SECURITY_ATTRIBUTES {
        nLength: size_of::<SECURITY_ATTRIBUTES>() as u32,
        lpSecurityDescriptor: sd.0,
        bInheritHandle: false.into(),
    };

    let pipe = unsafe {
        CreateNamedPipeW(
            PCWSTR(pipe_wide.as_ptr()),
            PIPE_ACCESS_DUPLEX,
            PIPE_TYPE_BYTE | PIPE_READMODE_BYTE | PIPE_WAIT | PIPE_REJECT_REMOTE_CLIENTS,
            4,
            65536,
            65536,
            5000,
            Some(&sa),
        )
    };
    let _ = unsafe { LocalFree(Some(HLOCAL(sd.0))) };

    if pipe.is_invalid() {
        return Err("CreateNamedPipeW returned INVALID_HANDLE_VALUE".to_string());
    }

    let mut handled = 0usize;
    loop {
        if let Some(limit) = max_requests {
            if handled >= limit {
                break;
            }
        }
        let connected = match unsafe { ConnectNamedPipe(pipe, None) } {
            Ok(()) => true,
            Err(e) => e.code() == ERROR_PIPE_CONNECTED.to_hresult(),
        };
        if connected {
            let mut req_bytes = Vec::new();
            let mut chunk = [0u8; 4096];
            loop {
                let mut read_n = 0u32;
                let ok = unsafe { ReadFile(pipe, Some(&mut chunk), Some(&mut read_n), None) };
                if ok.is_err() || read_n == 0 {
                    break;
                }
                req_bytes.extend_from_slice(&chunk[..read_n as usize]);
                if req_bytes.contains(&b'\n') || req_bytes.len() > 65536 {
                    break;
                }
            }
            let resp = match serde_json::from_slice::<MftRequest>(
                req_bytes
                    .split(|&b| b == b'\n')
                    .next()
                    .unwrap_or(&req_bytes),
            ) {
                Ok(req) => handler(req),
                Err(e) => MftResponse::Error {
                    code: "bad_request".to_string(),
                    message: e.to_string(),
                },
            };
            if let Ok(mut out) = serde_json::to_vec(&resp) {
                out.push(b'\n');
                let _ = write_all_pipe(pipe, &out);
                let _ = unsafe { FlushFileBuffers(pipe) };
            }
            let _ = unsafe { DisconnectNamedPipe(pipe) };
            handled += 1;
        }
    }
    let _ = unsafe { CloseHandle(pipe) };
    Ok(())
}

#[cfg(not(windows))]
pub fn serve_named_pipe(_pipe_name: &str) -> Result<(), String> {
    Err("NTFS MFT helper is Windows-only".to_string())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sddl_descriptor_and_ping_protocol_are_valid() {
        verify_read_only_pipe_sddl().expect("valid SDDL");
        let resp = handle_request(MftRequest::Ping);
        match resp {
            MftResponse::Pong { version, read_only } => {
                assert_eq!(version, MFT_HELPER_VERSION);
                assert!(read_only);
            }
            other => panic!("unexpected response: {other:?}"),
        }
    }

    #[cfg(windows)]
    #[test]
    fn large_snapshot_exceeding_64kb_transfers_intact_over_pipe() {
        use sbup_ntfs::{MftEntry, MftUsnScanner};
        use std::thread;
        use std::time::{Duration, SystemTime, UNIX_EPOCH};

        let nonce = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_nanos())
            .unwrap_or(1);
        let pipe = format!(r"\\.\pipe\SbupMftTest_{nonce}");
        let pipe_srv = pipe.clone();

        let srv = thread::spawn(move || {
            serve_named_pipe_with_limit(&pipe_srv, Some(1), |_req| {
                let entries: Vec<MftEntry> = (0..1800)
                    .map(|i| MftEntry {
                        mft_file_id: i + 100,
                        parent_file_id: 5,
                        rel_path: format!("Folder_{:02}/Document_{:05}_Quarterly_Report.pdf", i % 20, i),
                        ext: ".pdf".to_string(),
                        size_bytes: 4096 + i,
                        mtime_ns: 1_700_000_000_000_000_000,
                        is_dir: false,
                        is_reparse_point: false,
                    })
                    .collect();
                MftResponse::VolumeSnapshot {
                    volume_serial: 42,
                    usn_journal_id: 7,
                    next_usn: 99,
                    entries,
                    elapsed_ms: 1.5,
                }
            })
        });

        let client = MftUsnScanner {
            pipe_name: pipe,
            ..MftUsnScanner::default()
        };
        let mut resp = None;
        for _ in 0..30 {
            match client.send_request(&MftRequest::EnumVolume {
                drive_letter: 'C',
                root_subpath: String::new(),
            }) {
                Ok(r) => {
                    resp = Some(r);
                    break;
                }
                Err(_) => thread::sleep(Duration::from_millis(25)),
            }
        }
        let got = resp.expect("large pipe response");
        match got {
            MftResponse::VolumeSnapshot { entries, .. } => assert_eq!(entries.len(), 1800),
            other => panic!("unexpected snapshot response: {other:?}"),
        }
        srv.join().expect("server thread").expect("server ok");
    }
}
