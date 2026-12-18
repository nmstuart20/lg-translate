//! Getting a screenshot on Windows: the clipboard image (after Alt+PrtScn)
//! or the whole screen, using only APIs that Windows XP has.
//!
//! The clipboard's DIB decoder is plain Rust, independent of Win32, so even
//! unusual desktop colour depths can be tested without a matching display.

// Outside Windows only the tests use the decoder.
#![cfg_attr(not(windows), allow(dead_code))]

use anyhow::{bail, ensure, Context, Result};
use image::RgbImage;
use std::time::Duration;

/// The image on the clipboard (e.g. after Alt+PrtScn), from CF_DIB.
pub fn from_clipboard() -> Result<RgbImage> {
    #[cfg(windows)]
    {
        win::from_clipboard()
    }
    #[cfg(not(windows))]
    bail!("capture is Windows-only; pass an image file instead")
}

/// The whole virtual screen (all monitors) after sleeping `delay`.
pub fn screen(delay: Duration) -> Result<RgbImage> {
    #[cfg(windows)]
    {
        win::screen(delay)
    }
    #[cfg(not(windows))]
    {
        let _ = delay;
        bail!("capture is Windows-only; pass an image file instead")
    }
}

const BI_RGB: u32 = 0;
const BI_BITFIELDS: u32 = 3;

fn field<const N: usize>(bytes: &[u8], offset: usize) -> Result<[u8; N]> {
    bytes
        .get(offset..)
        .and_then(|s| s.first_chunk())
        .copied()
        .context("truncated DIB header or bit masks")
}

/// Decode a packed CF_DIB (BITMAPINFOHEADER or larger, optional masks and
/// colour table, then pixels). There is no BMP file header or pixel offset.
pub fn parse_dib(bytes: &[u8]) -> Result<RgbImage> {
    let size = u32::from_le_bytes(field(bytes, 0)?) as usize;
    ensure!(
        size >= 40,
        "unsupported DIB header size {size} (expected at least 40)"
    );
    let mut data = bytes.get(size..).context("truncated DIB header")?;
    let width = i32::from_le_bytes(field(bytes, 4)?);
    let height = i32::from_le_bytes(field(bytes, 8)?);
    let planes = u16::from_le_bytes(field(bytes, 12)?);
    let bpp = u16::from_le_bytes(field(bytes, 14)?) as usize;
    let compression = u32::from_le_bytes(field(bytes, 16)?);
    let mut colours = u32::from_le_bytes(field(bytes, 32)?) as usize;
    ensure!(planes == 1, "expected one DIB plane, got {planes}");

    let masks = match (compression, bpp) {
        (BI_RGB, 1 | 4 | 8 | 24 | 32) => None,
        (BI_RGB, 16) => Some([0x7c00, 0x03e0, 0x001f]), // 5-5-5
        (BI_BITFIELDS, 16 | 24 | 32) => {
            // The masks start at byte 40 in both layouts. Only the original
            // BITMAPINFOHEADER leaves them out of its reported size.
            if size == 40 {
                data = data.get(12..).context("truncated DIB bit masks")?;
            } else {
                ensure!(size >= 52, "DIB header too short for bit masks");
            }
            let masks = [
                u32::from_le_bytes(field(bytes, 40)?),
                u32::from_le_bytes(field(bytes, 44)?),
                u32::from_le_bytes(field(bytes, 48)?),
            ];
            let mut used = 0;
            for mask in masks {
                ensure!(
                    mask != 0 && mask & used == 0 && mask.leading_zeros() >= 32 - bpp as u32,
                    "invalid DIB bit mask {mask:#x}"
                );
                let max = mask >> mask.trailing_zeros();
                ensure!(
                    max & max.wrapping_add(1) == 0,
                    "non-contiguous DIB bit mask {mask:#x}"
                );
                used |= mask;
            }
            Some(masks)
        }
        _ => bail!("unsupported DIB format: {bpp} bpp, compression {compression}"),
    };

    if bpp <= 8 {
        let limit = 1 << bpp;
        if colours == 0 {
            colours = limit;
        }
        ensure!(
            colours <= limit,
            "too many DIB palette entries for {bpp} bpp"
        );
    }
    // Even true-colour DIBs can carry an optional table of suggested colours.
    let table_len = colours
        .checked_mul(4)
        .context("DIB colour table too large")?;
    let (palette, pixels) = data
        .split_at_checked(table_len)
        .context("truncated DIB colour table")?;
    Layout::new(width, height, bpp)?.decode(pixels, palette, masks)
}

/// Validate the byte count before allocating, or borrowing a GDI section as
/// a slice. A 32-bit process can run out of address space well before 4 GiB.
struct Layout {
    width: usize,
    height: usize,
    top_down: bool,
    bpp: usize,
    stride: usize,
    len: usize,
}

impl Layout {
    fn new(width: i32, height: i32, bpp: usize) -> Result<Self> {
        ensure!(
            (1..=32768).contains(&width) && (1..=32768).contains(&height.unsigned_abs()),
            "invalid DIB dimensions {width} x {height}"
        );
        let top_down = height < 0;
        let (width, height) = (width as usize, height.unsigned_abs() as usize);
        // Width and bit depth are bounded above, and every row is DWORD-aligned.
        let stride = (width * bpp).div_ceil(32) * 4;
        let len = stride
            .checked_mul(height)
            .filter(|&n| n <= isize::MAX as usize)
            .context("DIB pixel data too large")?;
        Ok(Self {
            width,
            height,
            top_down,
            bpp,
            stride,
            len,
        })
    }

    fn decode(&self, pixels: &[u8], palette: &[u8], masks: Option<[u32; 3]>) -> Result<RgbImage> {
        ensure!(pixels.len() >= self.len, "truncated DIB pixel data");
        let len = self
            .width
            .checked_mul(self.height)
            .and_then(|n| n.checked_mul(3))
            .context("RGB image too large")?;
        let mut rgb = Vec::new();
        rgb.try_reserve_exact(len)
            .context("cannot allocate RGB image")?;
        let bpp = self.bpp;
        for y in 0..self.height {
            let src = if self.top_down {
                y
            } else {
                self.height - 1 - y
            };
            let row = &pixels[src * self.stride..(src + 1) * self.stride];
            for x in 0..self.width {
                let colour = if let Some(masks) = masks {
                    let n = bpp / 8;
                    let mut bytes = [0; 4];
                    bytes[..n].copy_from_slice(&row[x * n..(x + 1) * n]);
                    let pixel = u32::from_le_bytes(bytes);
                    masks.map(|mask| {
                        let shift = mask.trailing_zeros();
                        let max = (mask >> shift) as u64;
                        let value = ((pixel & mask) >> shift) as u64;
                        ((value * 255 + max / 2) / max) as u8
                    })
                } else if bpp <= 8 {
                    // Indexed pixels are packed most significant bit first.
                    let bit = x * bpp;
                    let index = (row[bit / 8] as usize >> (8 - bpp - bit % 8)) & ((1 << bpp) - 1);
                    let quad = palette
                        .get(index * 4..index * 4 + 4)
                        .context("DIB pixel index outside colour table")?;
                    [quad[2], quad[1], quad[0]]
                } else {
                    // BI_RGB's fourth byte is often zero, even for opaque pixels.
                    let i = x * (bpp / 8);
                    [row[i + 2], row[i + 1], row[i]]
                };
                rgb.extend_from_slice(&colour);
            }
        }
        RgbImage::from_raw(self.width as u32, self.height as u32, rgb)
            .context("invalid RGB image size")
    }
}

#[cfg(windows)]
mod win {
    use super::{parse_dib, Layout, BI_RGB};
    use anyhow::{bail, Context, Result};
    use image::RgbImage;
    use std::{mem, ptr::null_mut, slice, thread, time::Duration};
    use windows_sys::{
        core::{s, w, BOOL},
        Win32::{
            Foundation::{GetLastError, SetLastError, ERROR_SUCCESS},
            Graphics::Gdi::{
                BitBlt, CreateCompatibleDC, CreateDIBSection, DeleteDC, DeleteObject, GdiFlush,
                GetDC, ReleaseDC, SelectObject, BITMAPINFO, BITMAPINFOHEADER, CAPTUREBLT,
                DIB_RGB_COLORS, SRCCOPY,
            },
            System::{
                DataExchange::{
                    CloseClipboard, GetClipboardData, IsClipboardFormatAvailable, OpenClipboard,
                },
                LibraryLoader::{GetModuleHandleW, GetProcAddress},
                Memory::{GlobalLock, GlobalSize, GlobalUnlock},
                Ole::CF_DIB,
            },
            UI::WindowsAndMessaging::{
                GetSystemMetrics, SM_CXSCREEN, SM_CXVIRTUALSCREEN, SM_CYSCREEN, SM_CYVIRTUALSCREEN,
                SM_XVIRTUALSCREEN, SM_YVIRTUALSCREEN,
            },
        },
    };

    fn check(ok: bool, api: &str) -> Result<()> {
        if !ok {
            // SAFETY: Read the calling thread's error before any further Win32 calls.
            let code = unsafe { GetLastError() };
            bail!("{api} failed (GetLastError = {code})");
        }
        Ok(())
    }

    /// Report cleanup failures on success. On early return, still run the
    /// pending cleanups in reverse order while preserving the original error.
    struct Guard<F: FnOnce() -> Result<()>>(Option<F>);

    impl<F: FnOnce() -> Result<()>> Guard<F> {
        fn new(cleanup: F) -> Self {
            Self(Some(cleanup))
        }

        fn release(&mut self) -> Result<()> {
            self.0.take().map_or(Ok(()), |cleanup| cleanup())
        }
    }

    impl<F: FnOnce() -> Result<()>> Drop for Guard<F> {
        fn drop(&mut self) {
            let _ = self.release();
        }
    }

    pub(super) fn from_clipboard() -> Result<RgbImage> {
        for attempt in 0..5 {
            // SAFETY: A reader can open the clipboard without an owner window.
            let opened = unsafe { OpenClipboard(null_mut()) } != 0;
            if opened || attempt == 4 {
                check(opened, "OpenClipboard")?;
                break;
            }
            thread::sleep(Duration::from_millis(20));
        }
        let mut clipboard = Guard::new(|| {
            // SAFETY: This thread successfully opened the clipboard above.
            check(unsafe { CloseClipboard() } != 0, "CloseClipboard")
        });

        // SAFETY: CF_DIB is a predefined format and the clipboard is open.
        if unsafe { IsClipboardFormatAvailable(CF_DIB as u32) } == 0 {
            bail!(
                "the clipboard holds no image; press Alt+PrtScn in the window to translate first"
            );
        }
        // SAFETY: CF_DIB returns a clipboard-owned HGLOBAL valid until close.
        let handle = unsafe { GetClipboardData(CF_DIB as u32) };
        check(!handle.is_null(), "GetClipboardData")?;
        // SAFETY: The clipboard stays open through the matching unlock.
        let data = unsafe { GlobalLock(handle) };
        check(!data.is_null(), "GlobalLock")?;
        let mut lock = Guard::new(|| {
            // SAFETY: Balance exactly one lock. Zero also means success when
            // the lock count reaches zero and the last error is NO_ERROR.
            unsafe {
                SetLastError(ERROR_SUCCESS);
                check(
                    GlobalUnlock(handle) != 0 || GetLastError() == ERROR_SUCCESS,
                    "GlobalUnlock",
                )
            }
        });
        // SAFETY: The HGLOBAL is still locked and owned by the clipboard.
        let len = unsafe { GlobalSize(handle) };
        check(len != 0, "GlobalSize")?;
        let mut bytes = Vec::new();
        bytes
            .try_reserve_exact(len)
            .context("cannot allocate clipboard copy")?;
        // SAFETY: The lock keeps all GlobalSize bytes readable during the copy.
        // Successful reservation of len bytes also bounds len by isize::MAX.
        bytes.extend_from_slice(unsafe { slice::from_raw_parts(data.cast::<u8>(), len) });
        lock.release()?;
        clipboard.release()?;
        parse_dib(&bytes)
    }

    /// XP has no DPI virtualization or SetProcessDPIAware export. A static
    /// import would keep the executable from starting there.
    fn enable_dpi_awareness() -> Result<()> {
        // SAFETY: user32 is already imported for clipboard and screen calls.
        let module = unsafe { GetModuleHandleW(w!("user32.dll")) };
        check(!module.is_null(), "GetModuleHandleW")?;
        // SAFETY: The module stays loaded and the export name is NUL-terminated.
        let proc = unsafe { GetProcAddress(module, s!("SetProcessDPIAware")) };
        if let Some(proc) = proc {
            // SAFETY: This is the system ABI and signature of SetProcessDPIAware.
            let set_aware: unsafe extern "system" fn() -> BOOL = unsafe { mem::transmute(proc) };
            // SAFETY: The function takes no arguments and is still loaded.
            check(unsafe { set_aware() } != 0, "SetProcessDPIAware")?;
        }
        Ok(())
    }

    pub(super) fn screen(delay: Duration) -> Result<RgbImage> {
        // Best effort: without it a scaled desktop is captured cropped, but
        // that still beats no capture at all.
        if let Err(err) = enable_dpi_awareness() {
            eprintln!("warning: {err:#}");
        }
        thread::sleep(delay);

        // SAFETY: These metrics take no pointers. The origin can be negative
        // when monitors are to the left of or above the primary display.
        let (x, y, width, height) = unsafe {
            let width = GetSystemMetrics(SM_CXVIRTUALSCREEN);
            let height = GetSystemMetrics(SM_CYVIRTUALSCREEN);
            if width == 0 || height == 0 {
                (
                    0,
                    0,
                    GetSystemMetrics(SM_CXSCREEN),
                    GetSystemMetrics(SM_CYSCREEN),
                )
            } else {
                (
                    GetSystemMetrics(SM_XVIRTUALSCREEN),
                    GetSystemMetrics(SM_YVIRTUALSCREEN),
                    width,
                    height,
                )
            }
        };
        check(width > 0 && height > 0, "GetSystemMetrics")?;
        let layout = Layout::new(width, -height, 32)?;
        let info = BITMAPINFO {
            bmiHeader: BITMAPINFOHEADER {
                biSize: mem::size_of::<BITMAPINFOHEADER>() as u32,
                biWidth: width,
                biHeight: -height,
                biPlanes: 1,
                biBitCount: 32,
                biCompression: BI_RGB,
                ..Default::default()
            },
            ..Default::default()
        };

        // SAFETY: A null window requests the desktop DC for this thread.
        let desktop = unsafe { GetDC(null_mut()) };
        check(!desktop.is_null(), "GetDC")?;
        let mut release_desktop = Guard::new(|| {
            // SAFETY: Same window and thread as GetDC.
            check(unsafe { ReleaseDC(null_mut(), desktop) } != 0, "ReleaseDC")
        });
        let mut bits = null_mut();
        // SAFETY: The header describes an unpaletted 32-bit DIB. GDI owns
        // the backing storage and writes its address to bits.
        let bitmap =
            unsafe { CreateDIBSection(desktop, &info, DIB_RGB_COLORS, &mut bits, null_mut(), 0) };
        check(!bitmap.is_null(), "CreateDIBSection")?;
        let mut delete_bitmap = Guard::new(|| {
            // SAFETY: The selection guard below runs first on early return.
            check(unsafe { DeleteObject(bitmap) } != 0, "DeleteObject")
        });
        check(!bits.is_null(), "CreateDIBSection")?;

        // Drop the memory DC before the bitmap even if restoring its selection fails.
        // SAFETY: The desktop DC is live.
        let target = unsafe { CreateCompatibleDC(desktop) };
        check(!target.is_null(), "CreateCompatibleDC")?;
        let mut delete_target = Guard::new(|| {
            // SAFETY: This memory DC belongs to us.
            check(unsafe { DeleteDC(target) } != 0, "DeleteDC")
        });
        // SAFETY: This bitmap is new and the target is a memory DC.
        let previous = unsafe { SelectObject(target, bitmap) };
        check(!previous.is_null(), "SelectObject")?;
        let mut restore = Guard::new(|| {
            // SAFETY: Restore the original bitmap to its still-live DC.
            check(
                !unsafe { SelectObject(target, previous) }.is_null(),
                "SelectObject",
            )
        });

        // SAFETY: The destination bitmap covers the entire requested rectangle.
        let copied = unsafe {
            BitBlt(
                target,
                0,
                0,
                width,
                height,
                desktop,
                x,
                y,
                SRCCOPY | CAPTUREBLT,
            )
        };
        check(copied != 0, "BitBlt")?;
        // SAFETY: Finish this thread's pending drawing before reading the bits.
        check(unsafe { GdiFlush() } != 0, "GdiFlush")?;
        restore.release()?;
        delete_target.release()?;
        release_desktop.release()?;

        // SAFETY: The flushed, deselected bitmap remains alive throughout
        // decoding. The layout matches the header supplied to CreateDIBSection.
        let pixels = unsafe { slice::from_raw_parts(bits.cast::<u8>(), layout.len) };
        let image = layout.decode(pixels, &[], None)?;
        delete_bitmap.release()?;
        Ok(image)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn header(size: u32, width: i32, height: i32, bpp: u16, compression: u32) -> Vec<u8> {
        let mut dib = vec![0; size as usize];
        dib[..4].copy_from_slice(&size.to_le_bytes());
        dib[4..8].copy_from_slice(&width.to_le_bytes());
        dib[8..12].copy_from_slice(&height.to_le_bytes());
        dib[12..14].copy_from_slice(&1u16.to_le_bytes());
        dib[14..16].copy_from_slice(&bpp.to_le_bytes());
        dib[16..20].copy_from_slice(&compression.to_le_bytes());
        dib
    }

    #[test]
    fn bottom_up_24_with_padding() -> Result<()> {
        let mut dib = header(40, 3, 2, 24, BI_RGB);
        dib.extend([12, 11, 10, 15, 14, 13, 18, 17, 16, 99, 99, 99]);
        dib.extend([3, 2, 1, 6, 5, 4, 9, 8, 7, 99, 99, 99]);
        let image = parse_dib(&dib)?;
        assert_eq!(image.dimensions(), (3, 2));
        assert_eq!(image.into_raw(), (1..=18).collect::<Vec<u8>>());
        Ok(())
    }

    #[test]
    fn top_down_32_ignores_alpha() -> Result<()> {
        let mut dib = header(40, 1, -2, 32, BI_RGB);
        dib.extend([30, 20, 10, 0, 60, 50, 40, 255]);
        assert_eq!(parse_dib(&dib)?.into_raw(), [10, 20, 30, 40, 50, 60]);
        Ok(())
    }

    #[test]
    fn external_32_bit_masks_scale_and_round() -> Result<()> {
        let mut dib = header(40, 1, 1, 32, BI_BITFIELDS);
        // Red in the low ten bits, green in the next ten, blue in the next ten.
        for mask in [0x3ffu32, 0xffc00, 0x3ff00000] {
            dib.extend(mask.to_le_bytes());
        }
        dib.extend((0xc0000000u32 | (512 << 10) | 1023).to_le_bytes());
        assert_eq!(parse_dib(&dib)?.into_raw(), [255, 128, 0]);
        Ok(())
    }

    #[test]
    fn v5_embeds_masks_and_skips_optional_table() -> Result<()> {
        let mut dib = header(124, 1, 1, 32, BI_BITFIELDS);
        dib[32..36].copy_from_slice(&1u32.to_le_bytes());
        dib[40..52].copy_from_slice(&[255, 0, 0, 0, 0, 255, 0, 0, 0, 0, 255, 0]);
        dib.extend([0, 0, 0, 0, 11, 22, 33, 0]);
        assert_eq!(parse_dib(&dib)?.into_raw(), [11, 22, 33]);
        Ok(())
    }

    #[test]
    fn v4_24_bit_masks() -> Result<()> {
        let mut dib = header(108, 1, 1, 24, BI_BITFIELDS);
        dib[40..52].copy_from_slice(&[255, 0, 0, 0, 0, 255, 0, 0, 0, 0, 255, 0]);
        dib.extend([1, 2, 3, 0]);
        assert_eq!(parse_dib(&dib)?.into_raw(), [1, 2, 3]);
        Ok(())
    }

    #[test]
    fn sixteen_bit_555_and_565() -> Result<()> {
        let mut dib = header(40, 1, 1, 16, BI_RGB);
        dib.extend([0x1f, 0x7c, 0, 0]);
        assert_eq!(parse_dib(&dib)?.into_raw(), [255, 0, 255]);
        let mut dib = header(40, 1, 1, 16, BI_BITFIELDS);
        for mask in [0xf800u32, 0x07e0, 0x001f] {
            dib.extend(mask.to_le_bytes());
        }
        dib.extend([0xe0, 0x07, 0, 0]);
        assert_eq!(parse_dib(&dib)?.into_raw(), [0, 255, 0]);
        Ok(())
    }

    const PALETTE: [u8; 8] = [3, 2, 1, 0, 6, 5, 4, 0];

    #[test]
    fn eight_bit_short_palette() -> Result<()> {
        let mut dib = header(40, 2, 1, 8, BI_RGB);
        dib[32..36].copy_from_slice(&2u32.to_le_bytes());
        dib.extend(PALETTE);
        dib.extend([1, 0, 0, 0]);
        assert_eq!(parse_dib(&dib)?.into_raw(), [4, 5, 6, 1, 2, 3]);
        dib[48] = 2;
        assert!(parse_dib(&dib).is_err());
        Ok(())
    }

    #[test]
    fn four_bit_high_nibble_first() -> Result<()> {
        let mut dib = header(40, 3, 1, 4, BI_RGB);
        dib[32..36].copy_from_slice(&2u32.to_le_bytes());
        dib.extend(PALETTE);
        dib.extend([0x10, 0x1f, 0, 0]);
        assert_eq!(parse_dib(&dib)?.into_raw(), [4, 5, 6, 1, 2, 3, 4, 5, 6]);
        Ok(())
    }

    #[test]
    fn one_bit_default_palette_size() -> Result<()> {
        let mut dib = header(40, 3, 1, 1, BI_RGB);
        dib.extend(PALETTE);
        dib.extend([0b01000000, 0, 0, 0]);
        assert_eq!(parse_dib(&dib)?.into_raw(), [1, 2, 3, 4, 5, 6, 1, 2, 3]);
        Ok(())
    }

    #[test]
    fn truncated_header_masks_table_or_pixels() {
        let mut dib = header(40, 1, 1, 24, BI_BITFIELDS);
        dib[32..36].copy_from_slice(&1u32.to_le_bytes());
        for mask in [0xff0000u32, 0xff00, 0xff] {
            dib.extend(mask.to_le_bytes());
        }
        dib.extend([0; 8]);
        assert!(parse_dib(&dib).is_ok());
        for len in 0..dib.len() {
            assert!(parse_dib(&dib[..len]).is_err(), "accepted {len} bytes");
        }
    }

    #[test]
    fn invalid_dimensions() {
        for (w, h) in [(0, 1), (-1, 1), (1, 0), (1, i32::MIN), (32769, 1)] {
            let mut dib = header(40, w, h, 32, BI_RGB);
            dib.extend([0; 4]);
            assert!(parse_dib(&dib).is_err());
        }
        assert!(parse_dib(&header(40, 32768, 32768, 32, BI_RGB)).is_err());
    }

    #[test]
    fn unsupported_compression() {
        for compression in [1, 2, 4, 5] {
            let mut dib = header(40, 1, 1, 24, compression);
            dib.extend([0; 4]);
            assert!(parse_dib(&dib).is_err());
        }
    }

    #[test]
    fn invalid_headers_and_masks() {
        let mut dib = header(40, 1, 1, 32, BI_BITFIELDS);
        dib.extend([0; 16]);
        assert!(parse_dib(&dib).is_err());
        dib[16] = 0;
        dib[12] = 2;
        assert!(parse_dib(&dib).is_err());
        dib[12] = 1;
        dib[0] = 12;
        assert!(parse_dib(&dib).is_err());
    }

    #[cfg(not(windows))]
    #[test]
    fn non_windows_capture_returns_immediately() {
        let message = "capture is Windows-only; pass an image file instead";
        assert_eq!(from_clipboard().unwrap_err().to_string(), message);
        assert_eq!(screen(Duration::ZERO).unwrap_err().to_string(), message);
    }
}
