// The same ordered, one-sided textured planes as the headless renderer.
const vertex = `#version 300 es
uniform vec3 origin, across, down, eye, translation;
uniform vec2 facing, rotation;
uniform vec4 lens;
uniform bool flip;
out vec2 uv;
void main() {
  uv = vec2(gl_VertexID & 1, gl_VertexID >> 1);
  vec3 p = origin + across * uv.x + down * uv.y;
  p.xy = mat2(rotation, -rotation.y, rotation.x) * p.xy;
  p += translation - eye;
  float depth = dot(facing, p.xy);
  float right = dot(vec2(facing.y, -facing.x), p.xy);
  gl_Position = vec4(right * lens.x, p.z * lens.y + depth * lens.z,
                     depth - 2.0 * lens.w, depth);
  if (flip) uv.x = 1.0 - uv.x;
}`;

const fragment = `#version 300 es
precision highp float;
uniform sampler2D material;
uniform float shade;
in vec2 uv;
out vec4 color;
void main() {
  color = texture(material, uv);
  color.rgb *= 1.0 - shade * vec3(0.43, 0.36, 0.28);
}`;

function program(gl) {
  const result = gl.createProgram();
  for (const [type, source] of [[gl.VERTEX_SHADER, vertex], [gl.FRAGMENT_SHADER, fragment]]) {
    const shader = gl.createShader(type);
    gl.shaderSource(shader, source);
    gl.compileShader(shader);
    if (!gl.getShaderParameter(shader, gl.COMPILE_STATUS)) throw Error(gl.getShaderInfoLog(shader));
    gl.attachShader(result, shader);
  }
  gl.linkProgram(result);
  if (!gl.getProgramParameter(result, gl.LINK_STATUS)) throw Error(gl.getProgramInfoLog(result));
  gl.useProgram(result);
  const uniforms = {};
  for (let i = 0; i < gl.getProgramParameter(result, gl.ACTIVE_UNIFORMS); i++) {
    const {name} = gl.getActiveUniform(result, i);
    uniforms[name] = gl.getUniformLocation(result, name);
  }
  return uniforms;
}

async function loadMaterial(gl, name) {
  const image = new Image();
  image.src = new URL(`./${name}.webp`, import.meta.url);
  await image.decode();
  if (name === "rim" || name === "cab") return [name, image];
  const texture = gl.createTexture();
  gl.bindTexture(gl.TEXTURE_2D, texture);
  gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, gl.RGBA, gl.UNSIGNED_BYTE, image);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR_MIPMAP_LINEAR);
  const ext = gl.getExtension("EXT_texture_filter_anisotropic");
  if (ext) gl.texParameterf(gl.TEXTURE_2D, ext.TEXTURE_MAX_ANISOTROPY_EXT,
    Math.min(8, gl.getParameter(ext.MAX_TEXTURE_MAX_ANISOTROPY_EXT)));
  gl.generateMipmap(gl.TEXTURE_2D);
  return [name, texture];
}

function dashboard(g, {cab, rim}, {steer, speed, elapsed}) {
  g.drawImage(cab, 0, 0);
  g.save();
  g.translate(680, 937);
  g.rotate(-steer * 4 * Math.PI / 180);
  g.drawImage(rim, -312, -312);
  g.restore();
  for (const [x, y, angle] of [[589, 806, 270 - steer * 120 / 32], [770, 810, 150 + Math.abs(speed) * 3.6 * 12]]) {
    g.save();
    g.translate(x, y);
    g.rotate(angle * Math.PI / 180);
    g.fillStyle = "#ff5933";
    g.fillRect(0, -2, 56, 4);
    g.fillStyle = "#171619";
    g.strokeStyle = "#433939";
    g.lineWidth = 2;
    g.beginPath();
    g.arc(0, 0, 9, 0, 2 * Math.PI);
    g.fill();
    g.stroke();
    g.restore();
  }
  g.textBaseline = "middle";
  g.textAlign = "center";
  g.fillStyle = "#ffb660";
  g.font = "bold 40px sans-serif";
  g.fillText(speed < 0 ? "R" : speed > 0 ? "D" : "N", 980, 742);
  g.fillStyle = "#e3faff";
  g.font = "bold 26px sans-serif";
  g.fillText(`${Math.abs(speed).toFixed(1)} m/s`, 1073, 742);
  g.fillStyle = "#9dbbd1";
  g.font = "24px sans-serif";
  g.fillText(`${steer >= 0 ? "+" : ""}${steer.toFixed(0)}°   ${elapsed.toFixed(1)} s`, 1063, 787);
}

export async function createRenderer(canvas, scene) {
  const g = canvas.getContext("2d");
  const yard = document.createElement("canvas");
  yard.width = canvas.width;
  yard.height = canvas.height;
  const gl = yard.getContext("webgl2", {alpha: false, depth: false});
  if (!gl) throw Error("WebGL 2 not supported");
  const u = program(gl);
  gl.pixelStorei(gl.UNPACK_PREMULTIPLY_ALPHA_WEBGL, true);
  gl.enable(gl.BLEND);
  gl.blendFunc(gl.ONE, gl.ONE_MINUS_SRC_ALPHA);
  gl.enable(gl.CULL_FACE);
  gl.clearColor(0.51, 0.47, 0.42, 1);
  const names = new Set(["cab", "rim", ...scene.surfaces.map(s => s.texture)]);
  const materials = Object.fromEntries(await Promise.all([...names].map(n => loadMaterial(gl, n))));

  return (pose, glance = 0) => {
    const c = Math.cos(pose.cab), s = Math.sin(pose.cab);
    const rearX = pose.x + scene.rear * Math.cos(pose.trailer);
    const shade = Math.min(1, Math.max(0, (rearX - scene.entrance) / -scene.rear));
    gl.clear(gl.COLOR_BUFFER_BIT);
    for (const camera of scene.cameras) {
      const {rect: [x, y, w, h], eye: [a, b, z], mirror, focal, horizon} = camera;
      const yaw = pose.cab + camera.yaw + (mirror ? 0 : glance);
      gl.viewport(x, yard.height - y - h, w, h);
      gl.frontFace(mirror ? gl.CW : gl.CCW);
      gl.uniform2f(u.facing, Math.cos(yaw), Math.sin(yaw));
      gl.uniform4f(u.lens, (mirror ? -2 : 2) * focal / w, 2 * focal / h, 1 - 2 * horizon / h, scene.near);
      const eye = [pose.x + a*c - b*s, pose.y + a*s + b*c, z];
      for (const {texture, origin, across, down, frame, flip} of scene.surfaces) {
        const moving = frame === "cab" || frame === "trailer";
        const angle = moving ? pose[frame] : 0;
        gl.uniform3fv(u.eye, frame === "sky" ? [0, 0, 0] : eye);
        gl.uniform3fv(u.translation, moving ? [pose.x, pose.y, 0] : [0, 0, 0]);
        gl.uniform2f(u.rotation, Math.cos(angle), Math.sin(angle));
        const body = frame === "trailer" && (texture === "trailer" || texture === "front");
        gl.uniform1f(u.shade, body ? shade : 0);
        gl.uniform3fv(u.origin, origin);
        gl.uniform3fv(u.across, across);
        gl.uniform3fv(u.down, down);
        gl.uniform1i(u.flip, flip);
        gl.bindTexture(gl.TEXTURE_2D, materials[texture]);
        gl.drawArrays(gl.TRIANGLE_STRIP, 0, 4);
      }
    }
    g.drawImage(yard, 0, 0);
    dashboard(g, materials, pose);
  };
}
