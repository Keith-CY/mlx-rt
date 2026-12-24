//! The images of a request: read and resized off the worker, their embeddings made by the
//! model's vision tower on it and kept by the hash of their pixels.
use std::sync::Arc;

use mlx_rt::serve::{content_hash, Media, MediaCache};
use mlx_rt::{Array, Error, Owned, Priority, Step, Worker};
use mlx_rt_chat::{data_url, Failure};
use mlx_rt_models::{ImageEncoder, ImageReader, PreparedImage};

use crate::request::{expand_images, Placed};

/// A hash of an image as the tower sees it, which names the blocks that hold its tokens: of its
/// height, its width and its pixels, the same in every process and every version of the program
/// ([`content_hash`]), since the disk tier keeps blocks by their names. A caller that keeps
/// what it knows of an image by the file it came in (the tokens it takes, its embeddings) hashes
/// the file's bytes with [`content_hash`] instead, before the image is read, places its tokens
/// with [`place_images`](crate::place_images) and gives the embeddings as
/// [`Prepared::media`](crate::Prepared::media).
pub fn image_hash(image: &PreparedImage) -> [u8; 16] {
    let mut bytes = Vec::with_capacity(16 + 4 * image.pixels.len());
    bytes.extend_from_slice(&(image.height as u64).to_le_bytes());
    bytes.extend_from_slice(&(image.width as u64).to_le_bytes());
    for value in &image.pixels {
        bytes.extend_from_slice(&value.to_bits().to_le_bytes());
    }
    content_hash(&bytes)
}

/// The vision tower on the worker, and how images are read elsewhere.
pub struct Images {
    worker: Arc<Worker>,
    eyes: Owned<Box<dyn ImageEncoder>>,
    reader: Arc<dyn ImageReader>,
    /// The embeddings of the images last shown, by the hash of their pixels
    seen: MediaCache<[u8; 16], Owned<Array>>,
}

impl Images {
    /// `eyes` is the tower, owned by `worker`, which is the batcher's; `seen` keeps the
    /// embeddings of the images last shown, so that a conversation's next turn runs the tower
    /// only on its new images (a cache of 0 bytes keeps none).
    pub fn new(
        worker: Arc<Worker>,
        eyes: Owned<Box<dyn ImageEncoder>>,
        reader: Arc<dyn ImageReader>,
        seen: MediaCache<[u8; 16], Owned<Array>>,
    ) -> Images {
        Images { worker, eyes, reader, seen }
    }

    pub fn reader(&self) -> &Arc<dyn ImageReader> {
        &self.reader
    }

    /// The images of `urls` (`data:` URLs of PNG or JPEG files, in the order the prompt has their
    /// placeholders) read and resized, and `prompt` with each placeholder replaced by the
    /// image's soft tokens between the begin and end tokens.
    pub fn place(&self, prompt: Vec<u32>, urls: &[String]) -> Result<(Vec<u32>, Placed), Failure> {
        expand_images(prompt, self.read(urls)?, self.reader.tokens())
    }

    /// The images of `urls` (`data:` URLs of PNG or JPEG files) read and resized.
    pub fn read(&self, urls: &[String]) -> Result<Vec<PreparedImage>, Failure> {
        let mut read = Vec::with_capacity(urls.len());
        for url in urls {
            read.push(self.reader.prepare(&data_url(url)?)?);
        }
        Ok(read)
    }

    /// The embeddings of an image, made on the batcher's worker and kept there, as a request's
    /// media. `start` is the index in the prompt of the image's first soft token.
    pub fn media(&self, start: usize, image: PreparedImage) -> mlx_rt::Result<Media> {
        let hash = image_hash(&image);
        let len = image.soft_tokens as u32;
        let (places, bidirectional) = (image.places.clone(), self.reader.bidirectional());
        let embeddings = match self.seen.get(&hash) {
            Some(seen) => seen,
            None => {
                let eyes = self.eyes.clone();
                let mut image = Some(image);
                let (embeddings, bytes) = self
                    .worker
                    .spawn_task(Priority::Normal, move |cx| {
                        let eyes = cx.borrow(&eyes)?;
                        let image = image.take().ok_or_else(|| Error::new("an image encoded twice"))?;
                        let embeddings = eyes.encode(&image)?;
                        drop(eyes);
                        // computed now: what is kept is the numbers, not a graph that holds the pixels
                        embeddings.eval()?;
                        let bytes = embeddings.len() * embeddings.dtype().map_or(4, |dtype| dtype.size());
                        Ok(Step::Done((cx.own(embeddings), bytes)))
                    })
                    .wait()?;
                self.seen.insert(hash, embeddings.clone(), bytes);
                embeddings
            }
        };
        Ok(Media { hash, start: start as u32, len, embeddings, bidirectional, places })
    }
}
