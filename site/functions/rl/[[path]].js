// Pages serves the whole static file even for Safari's two-byte video probe.
export async function onRequestGet({ request, env }) {
  const asset = await env.ASSETS.fetch(request);
  if (asset.status !== 200 || asset.headers.get("content-type") !== "video/mp4") {
    return asset;
  }

  const headers = new Headers(asset.headers);
  headers.set("Accept-Ranges", "bytes");
  const range = /^bytes=(\d*)-(\d*)$/i.exec(request.headers.get("Range") ?? "");
  const validator = request.headers.get("If-Range");
  if (!range || (!range[1] && !range[2]) || (validator && validator !== headers.get("ETag"))) {
    return new Response(asset.body, { headers });
  }

  const video = await asset.blob();
  const size = video.size;
  const [, first, last] = range;
  const start = first ? Number(first) : Math.max(0, size - Number(last));
  const end = first && last ? Math.min(Number(last), size - 1) : size - 1;
  if (start > end) {
    return new Response(null, {
      status: 416,
      headers: { "Content-Range": `bytes */${size}` },
    });
  }

  headers.set("Content-Range", `bytes ${start}-${end}/${size}`);
  headers.set("Content-Length", String(end - start + 1));
  return new Response(video.slice(start, end + 1), { status: 206, headers });
}
