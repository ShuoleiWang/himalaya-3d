// ───────────── GLSL ─────────────
// 大气：单次散射（瑞利 + 少量气溶胶），天空和地形的空气透视共用，所以地平线处两者自然接上。
const GLSL_ATMO = `
const float PI = 3.141592653589793;
const float RP = 6371000.0;
const float RA = 6451000.0;
const vec3  KR = vec3(5.8e-6, 13.5e-6, 33.1e-6);
const float HR = 8000.0;
const float KM = 2.2e-6;      // 高原空气很干净，气溶胶取得很低
const float HM = 2500.0;
const float MIE_BASE = 4000.0;
const float GM = 0.76;
const float ISUN = 22.0;

vec2 rsi(vec3 r0, vec3 rd, float sr) {
  float b = dot(rd, r0);
  float c = dot(r0, r0) - sr * sr;
  float d = b * b - c;
  if (d < 0.0) return vec2(1e9, -1e9);
  d = sqrt(d);
  return vec2(-b - d, -b + d);
}
float dMie(float h) { return exp(-max(h - MIE_BASE, 0.0) / HM); }

// 从 r0 沿 r 方向走 maxDist（或走到大气层顶），返回沿途散射进来的光 ins 和透过率 tr
void atmo(vec3 r, vec3 r0, vec3 sun, float maxDist, int iSteps, int jSteps, out vec3 ins, out vec3 tr) {
  vec2 p = rsi(r0, r, RA);
  float t1 = min(p.y, maxDist);
  if (t1 <= 0.0) { ins = vec3(0.0); tr = vec3(1.0); return; }
  float ds = t1 / float(iSteps);
  float mu = dot(r, sun), mumu = mu * mu, gg = GM * GM;
  float pR = 3.0 / (16.0 * PI) * (1.0 + mumu);
  float pM = 3.0 / (8.0 * PI) * ((1.0 - gg) * (mumu + 1.0)) / (pow(1.0 + gg - 2.0 * mu * GM, 1.5) * (2.0 + gg));
  vec3 sumR = vec3(0.0), sumM = vec3(0.0);
  float odR = 0.0, odM = 0.0, t = 0.0;
  for (int i = 0; i < iSteps; i++) {
    vec3 pos = r0 + r * (t + ds * 0.5);
    float h = length(pos) - RP;
    float sR = exp(-h / HR) * ds, sM = dMie(h) * ds;
    odR += sR; odM += sM;
    float js = rsi(pos, sun, RA).y / float(jSteps);
    float jR = 0.0, jM = 0.0, jt = 0.0;
    for (int j = 0; j < jSteps; j++) {
      float jh = length(pos + sun * (jt + js * 0.5)) - RP;
      jR += exp(-jh / HR) * js; jM += dMie(jh) * js;
      jt += js;
    }
    vec3 attn = exp(-(KM * (odM + jM) + KR * (odR + jR)));
    sumR += sR * attn; sumM += sM * attn;
    t += ds;
  }
  ins = ISUN * (pR * KR * sumR + pM * KM * sumM);
  tr = exp(-(KM * odM + KR * odR));
}

// 色调：中间调保持线性，只压高光，雪面不过曝
vec3 tonemap(vec3 x) {
  const float W = 1.7;
  return x * (1.0 + x / (W * W)) / (1.0 + x);
}
vec3 tonemapInv(vec3 y) {
  const float W = 1.7;
  y = min(y, vec3(0.999));
  vec3 b = 1.0 - y;
  return (-b + sqrt(b * b + 4.0 * y / (W * W))) * (0.5 * W * W);
}
`;

const VS_TERRAIN = `#version 300 es
precision highp float;
precision highp sampler2D;
${GLSL_ATMO}
layout(location=0) in vec3 aGrid;   // 格点 i, j（0–32）；裙边标记
uniform sampler2D uH;      // 这个节点所在的地形瓦片，257×257
uniform ivec2 uDemOff;     // 节点第一个采样点在瓦片里的位置
uniform vec4 uNode;        // xy：节点西北角相对相机的墨卡托坐标；z：每格的墨卡托边长；w：裙边下垂多少米
uniform vec4 uImgRect;     // 影像瓦片里的范围：xy 起点，zw 每格的增量
uniform float uKc;         // 相机所在纬度的 cos：墨卡托米 → 真实的米
uniform float uCamAlt;
uniform float uRange;      // 这一级网格的作用距离
uniform mat4 uPV;
uniform vec3 uSun;
out vec2 vUv;
out vec2 vMerc;
out float vW;
out vec3 vIns;
out vec3 vTr;

float hAt(vec2 g) { return texelFetch(uH, uDemOff + ivec2(g + 0.5), 0).r; }
// 以相机正下方的海平面点为原点：东、北、上（米）。减去地球曲率造成的下沉
vec3 place(vec2 g, float h) {
  vec2 xy = (uNode.xy + vec2(g.x, -g.y) * uNode.z) * uKc;
  return vec3(xy, h - dot(xy, xy) * (0.5 / RP) - uCamAlt);
}
void main() {
  vec2 g = aGrid.xy;
  float h = hAt(g);
  float d = length(place(g, h));
  float k = clamp((d - uRange * 0.75) / (uRange * 0.25), 0.0, 1.0);
  // 奇数格点随距离滑向偶数格点：细网格平滑过渡成粗一级的网格（粗一级瓦片的采样点正是这些偶数点）
  vec2 g2 = g - fract(g * 0.5) * 2.0;
  vec2 gm = mix(g, g2, k);
  vec3 pw = place(gm, mix(h, hAt(g2), k));
  pw.z -= aGrid.z * uNode.w;
  vUv = uImgRect.xy + gm * uImgRect.zw;
  vMerc = uNode.xy + vec2(gm.x, -gm.y) * uNode.z;
  gl_Position = uPV * vec4(pw, 1.0);
  vW = gl_Position.w;
  float dist = length(pw);
  atmo(pw / max(dist, 1.0), vec3(0.0, 0.0, RP + uCamAlt), uSun, dist, 6, 3, vIns, vTr);
}`;

const FS_TERRAIN = `#version 300 es
precision highp float;
precision highp sampler2D;
${GLSL_ATMO}
in vec2 vUv;
in vec2 vMerc;
in float vW;
in vec3 vIns;
in vec3 vTr;
uniform sampler2D uImg;    // 影像瓦片：存的是反射率的伽马编码
uniform sampler2D uMask;   // 覆盖范围（边缘模糊过），用来在数据边界淡出
uniform vec4 uMaskA;       // xy：相机处的贴图坐标；zw：每墨卡托米的增量
uniform float uEncMax;
uniform float uK, uExpo, uLogFar;
out vec4 o;

void main() {
  vec3 c = pow(texture(uImg, vUv).rgb, vec3(2.2)) * uEncMax;
  vec3 L = c * uK * vTr + vIns;
  vec3 y = tonemap(L * uExpo);
  float m = texture(uMask, uMaskA.xy + vec2(vMerc.x, -vMerc.y) * uMaskA.zw).r;
  o = vec4(pow(y, vec3(1.0 / 2.2)), smoothstep(0.50, 0.88, m));
  gl_FragDepth = log2(1.0 + max(vW, 0.0)) * uLogFar;
}`;

const VS_SKY = `#version 300 es
precision highp float;
out vec2 vNdc;
void main() {
  vec2 p = vec2(float((gl_VertexID << 1) & 2), float(gl_VertexID & 2)) * 2.0 - 1.0;
  vNdc = p;
  gl_Position = vec4(p, 1.0, 1.0);
}`;

const FS_SKY = `#version 300 es
precision highp float;
${GLSL_ATMO}
in vec2 vNdc;
uniform vec3 uF, uR, uU, uSun;
uniform vec2 uTan;
uniform float uCamAlt, uK, uExpo;
out vec4 o;
float hash(vec2 p) { return fract(sin(dot(p, vec2(12.9898, 78.233))) * 43758.5453); }
void main() {
  vec3 dir = normalize(uF + uR * (vNdc.x * uTan.x) + uU * (vNdc.y * uTan.y));
  vec3 r0 = vec3(0.0, 0.0, RP + uCamAlt);
  // 视线落到地形范围以外的地面时，用一个 4500 m 高的光滑球面当远方的高原
  vec2 g = rsi(r0, dir, RP + min(4500.0, uCamAlt - 50.0));
  bool hit = g.x > 0.0 && g.x < g.y;
  vec3 ins, tr;
  atmo(dir, r0, uSun, hit ? g.x : 1e9, 16, 6, ins, tr);
  vec3 L = ins;
  if (hit) L += vec3(0.20, 0.17, 0.14) * uK * tr;
  else L += tr * ISUN * 40.0 * smoothstep(0.999985, 0.99999, dot(dir, uSun));
  vec3 y = pow(tonemap(L * uExpo), vec3(1.0 / 2.2));
  y += (hash(gl_FragCoord.xy) - 0.5) / 255.0;   // 抖动，消掉天空渐变的色带
  o = vec4(y, 1.0);
}`;
