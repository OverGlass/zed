use crate::{DevicePixels, Pixels, Result, SharedString, Size, size};
use parking_lot::{Mutex, MutexGuard};
use smallvec::SmallVec;

use image::{Delay, Frame};
use std::{
    borrow::Cow,
    fmt,
    hash::Hash,
    sync::atomic::{AtomicU64, AtomicUsize, Ordering::SeqCst},
};

/// A source of assets for this app to use.
pub trait AssetSource: 'static + Send + Sync {
    /// Load the given asset from the source path.
    fn load(&self, path: &str) -> Result<Option<Cow<'static, [u8]>>>;

    /// List the assets at the given path.
    fn list(&self, path: &str) -> Result<Vec<SharedString>>;
}

impl AssetSource for () {
    fn load(&self, _path: &str) -> Result<Option<Cow<'static, [u8]>>> {
        Ok(None)
    }

    fn list(&self, _path: &str) -> Result<Vec<SharedString>> {
        Ok(vec![])
    }
}

/// A unique identifier for the image cache
#[derive(Copy, Clone, Debug, Eq, PartialEq, Ord, PartialOrd, Hash)]
pub struct ImageId(pub usize);

#[derive(PartialEq, Eq, Hash, Clone)]
#[expect(missing_docs)]
pub struct RenderImageParams {
    pub image_id: ImageId,
    pub frame_index: usize,
}

/// A cached and processed image, in BGRA format.
///
/// A `RenderImage` is usually built from decoded image frames via [`RenderImage::new`].
/// Video players and other streaming sources that need to avoid copying pixels into
/// a fresh `ImageBuffer` for every frame can instead use [`RenderImage::new_bgra`],
/// which allocates a fixed-size BGRA buffer owned by the `RenderImage`. The decoder
/// writes directly into that buffer via [`RenderImage::bgra_bytes_mut`] / [`RenderImage::bgra_bytes`]
/// and signals new content by calling [`RenderImage::mark_dirty`]. A monotonic epoch
/// is exposed via [`RenderImage::epoch`] so the paint side can gate atlas uploads.
pub struct RenderImage {
    /// The ID associated with this image
    pub id: ImageId,
    /// The scale factor of this image on render.
    pub(crate) scale_factor: f32,
    data: SmallVec<[Frame; 1]>,
    /// Optional writable BGRA buffer. Present when the image was created via
    /// [`RenderImage::new_bgra`]. The buffer is protected by a mutex so that
    /// decoder writes and paint-time reads cannot overlap.
    bgra: Option<BgraBuffer>,
}

struct BgraBuffer {
    size: Size<DevicePixels>,
    bytes: Mutex<Vec<u8>>,
    epoch: AtomicU64,
}

impl PartialEq for RenderImage {
    fn eq(&self, other: &Self) -> bool {
        self.id == other.id
    }
}

impl Eq for RenderImage {}

fn next_image_id() -> ImageId {
    static NEXT_ID: AtomicUsize = AtomicUsize::new(0);
    ImageId(NEXT_ID.fetch_add(1, SeqCst))
}

impl RenderImage {
    /// Create a new image from the given data.
    pub fn new(data: impl Into<SmallVec<[Frame; 1]>>) -> Self {
        Self {
            id: next_image_id(),
            scale_factor: 1.0,
            data: data.into(),
            bgra: None,
        }
    }

    /// Create a new BGRA-backed image of fixed size.
    ///
    /// The backing buffer is allocated once and reused for the lifetime of the
    /// `RenderImage`. The `ImageId` is stable, so the GPUI atlas tile allocated
    /// on the first paint is reused on every subsequent paint; the rendered
    /// pixels can be refreshed by locking the buffer, writing new bytes, and
    /// calling [`RenderImage::mark_dirty`]. Use [`crate::Window::paint_image_versioned`]
    /// on the paint side to skip GPU uploads when no new pixels have arrived.
    ///
    /// Byte layout is BGRA, tightly packed at `width * 4` bytes per row.
    pub fn new_bgra(width: u32, height: u32) -> Self {
        let len = (width as usize)
            .saturating_mul(height as usize)
            .saturating_mul(4);
        Self {
            id: next_image_id(),
            scale_factor: 1.0,
            data: SmallVec::new(),
            bgra: Some(BgraBuffer {
                size: size(DevicePixels(width as i32), DevicePixels(height as i32)),
                bytes: Mutex::new(vec![0u8; len]),
                epoch: AtomicU64::new(0),
            }),
        }
    }

    /// `true` if this image was allocated via [`RenderImage::new_bgra`].
    pub fn is_bgra(&self) -> bool {
        self.bgra.is_some()
    }

    /// Monotonic counter bumped by every [`RenderImage::mark_dirty`] call.
    /// Always `0` for non-BGRA images.
    pub fn epoch(&self) -> u64 {
        self.bgra
            .as_ref()
            .map_or(0, |b| b.epoch.load(std::sync::atomic::Ordering::Acquire))
    }

    /// Signal that the BGRA buffer contents have changed since the last mark.
    /// Called by the decoder after writing new pixels. No-op for non-BGRA images.
    pub fn mark_dirty(&self) {
        if let Some(b) = &self.bgra {
            b.epoch
                .fetch_add(1, std::sync::atomic::Ordering::Release);
        }
    }

    /// Lock the BGRA buffer for reading. Returns `None` for non-BGRA images.
    /// The returned guard holds the buffer's mutex — callers must release it
    /// promptly so decoder writes can proceed.
    pub fn bgra_bytes(&self) -> Option<MutexGuard<'_, Vec<u8>>> {
        self.bgra.as_ref().map(|b| b.bytes.lock())
    }

    /// Lock the BGRA buffer for writing. Returns `None` for non-BGRA images.
    /// The caller should call [`RenderImage::mark_dirty`] after the guard is
    /// dropped so the paint side knows new pixels are available.
    pub fn bgra_bytes_mut(&self) -> Option<MutexGuard<'_, Vec<u8>>> {
        self.bgra.as_ref().map(|b| b.bytes.lock())
    }

    /// Convert this image into a byte slice.
    ///
    /// Returns `None` for BGRA-backed images — those have interior mutability
    /// and must be accessed through [`RenderImage::bgra_bytes`] instead.
    pub fn as_bytes(&self, frame_index: usize) -> Option<&[u8]> {
        self.data
            .get(frame_index)
            .map(|frame| frame.buffer().as_raw().as_slice())
    }

    /// Get the size of this image, in pixels.
    pub fn size(&self, frame_index: usize) -> Size<DevicePixels> {
        if let Some(b) = &self.bgra {
            return b.size;
        }
        let (width, height) = self.data[frame_index].buffer().dimensions();
        size(width.into(), height.into())
    }

    /// Get the size of this image, in pixels for display, adjusted for the scale factor.
    pub(crate) fn render_size(&self, frame_index: usize) -> Size<Pixels> {
        self.size(frame_index)
            .map(|v| (v.0 as f32 / self.scale_factor).into())
    }

    /// Get the delay of this frame from the previous
    pub fn delay(&self, frame_index: usize) -> Delay {
        self.data[frame_index].delay()
    }

    /// Get the number of frames for this image.
    pub fn frame_count(&self) -> usize {
        if self.bgra.is_some() {
            return 1;
        }
        self.data.len()
    }
}

impl fmt::Debug for RenderImage {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("ImageData")
            .field("id", &self.id)
            .field("size", &self.size(0))
            .finish()
    }
}
