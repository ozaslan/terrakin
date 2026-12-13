#pragma once

namespace tkp::studio::shaders {

// ============================================================================
// 1. Point Cloud Pass (GLSL 330 Core — compatible with Intel UHD 620 & OpenGL 4.x)
//    Direct zero-copy reading of 24-byte OctreeVertex:
//      loc 0: vec3  aPos       (offset 0,  GL_FLOAT)
//      loc 1: vec3  aRgb       (offset 12, GL_UNSIGNED_BYTE normalized)
//      loc 2: uint  aClass     (offset 15, GL_UNSIGNED_BYTE integer)
//      loc 3: vec3  aNormal    (offset 16, GL_BYTE normalized)
//      loc 4: float aIntensity (offset 19, GL_UNSIGNED_BYTE normalized)
//      loc 5: float aScalar    (offset 20, GL_FLOAT)
//    Color Modes:
//      0=RGB, 1=Elevation, 2=Normal, 3=Intensity, 4=Scalar, 5=Class, 6=Solid Layer Tint
// ============================================================================

inline constexpr const char* kPointVert = R"GLSL(
#version 330 core

layout(location = 0) in vec3 aPos;
layout(location = 1) in vec3 aRgb;
layout(location = 2) in uint aClass;
layout(location = 3) in vec3 aNormal;
layout(location = 4) in float aIntensity;
layout(location = 5) in float aScalar;

uniform mat4 uView;
uniform mat4 uProj;
uniform float uPointSize;
uniform int uColorMode;
uniform vec3 uLayerTint;
uniform float uZMin;
uniform float uZMax;
uniform float uScalarMin;
uniform float uScalarMax;
uniform int uScalarFilterMode;
uniform float uScalarFilterMin;
uniform float uScalarFilterMax;
uniform float uViewportHeight;
uniform int uAttenuateSize;
uniform float uPointAlpha;

out vec3 vColor;
out float vLogDepth;

vec3 turboColormap(float x) {
  x = clamp(x, 0.0, 1.0);
  const vec4 kRedVec4   = vec4(0.13572138, 4.61539260, -42.66032258, 132.13108234);
  const vec4 kGreenVec4 = vec4(0.09140261, 2.19418839,   4.84296658, -14.18503333);
  const vec4 kBlueVec4  = vec4(0.10667330, 12.64194608, -60.58204836, 110.36276771);
  const vec2 kRedVec2   = vec2(-152.94239396, 59.28637943);
  const vec2 kGreenVec2 = vec2(   4.27729857,  2.82956604);
  const vec2 kBlueVec2  = vec2( -89.90310912, 27.34824973);
  vec4 v4 = vec4(1.0, x, x * x, x * x * x);
  vec2 v2 = v4.zw * v4.z;
  return clamp(vec3(
      dot(v4, kRedVec4)   + dot(v2, kRedVec2),
      dot(v4, kGreenVec4) + dot(v2, kGreenVec2),
      dot(v4, kBlueVec4)  + dot(v2, kBlueVec2)), 0.0, 1.0);
}

vec3 terrainColormap(float t) {
  t = clamp(t, 0.0, 1.0);
  vec3 c0 = vec3(0.24, 0.44, 0.72);  // Low ground: crisp slate-cerulean
  vec3 c1 = vec3(0.18, 0.66, 0.62);  // Lower bank: bright seafoam-teal
  vec3 c2 = vec3(0.46, 0.72, 0.36);  // Mid-height shrubs: fresh sage-lime
  vec3 c3 = vec3(0.86, 0.64, 0.24);  // Mid-upper canopy: warm ochre-gold
  vec3 c4 = vec3(0.76, 0.34, 0.56);  // High tree crowns: soft rose-plum
  if (t < 0.25) return mix(c0, c1, t / 0.25);
  if (t < 0.52) return mix(c1, c2, (t - 0.25) / 0.27);
  if (t < 0.80) return mix(c2, c3, (t - 0.52) / 0.28);
  return mix(c3, c4, (t - 0.80) / 0.20);
}

vec3 classPalette(uint cls) {
  if (cls == 0u) return vec3(0.55, 0.58, 0.62);
  if (cls == 1u) return vec3(0.28, 0.72, 0.42);
  if (cls == 2u) return vec3(0.76, 0.66, 0.44);
  if (cls == 3u) return vec3(0.66, 0.46, 0.28);
  if (cls == 4u) return vec3(0.18, 0.78, 0.78);
  if (cls == 5u) return vec3(0.68, 0.52, 0.86);
  if (cls == 6u) return vec3(0.92, 0.34, 0.26);
  uint h = (cls * 2654435761u) & 255u;
  return turboColormap(float(h) / 255.0);
}

void main() {
  if (uScalarFilterMode != 0) {
    bool inRange = (aScalar >= uScalarFilterMin && aScalar <= uScalarFilterMax);
    bool keep = (uScalarFilterMode == 1) ? inRange : !inRange;
    if (!keep) {
      gl_Position = vec4(2.0, 2.0, 2.0, 1.0);
      gl_PointSize = 0.0;
      vColor = vec3(0.0);
      vLogDepth = -1000.0;
      return;
    }
  }

  vec4 viewPos = uView * vec4(aPos, 1.0);
  gl_Position = uProj * viewPos;

  float eyeDepth = max(-viewPos.z, 1e-4);
  vLogDepth = log2(eyeDepth);

  float sz = uPointSize;
  if (uAttenuateSize != 0) {
    float scale = clamp(0.035 * uViewportHeight / max(eyeDepth, 1.0), 0.75, 2.5);
    sz = clamp(uPointSize * scale, 1.0, 14.0);
  }
  gl_PointSize = sz;

  float zNorm = (aPos.z - uZMin) / max(uZMax - uZMin, 1e-4);
  float sNorm = (aScalar - uScalarMin) / max(uScalarMax - uScalarMin, 1e-4);
  float nLen = length(aNormal);

  vec3 baseColor = aRgb;
  if (uColorMode == 1) {
    baseColor = terrainColormap(zNorm);
  } else if (uColorMode == 2) {
    baseColor = (nLen > 0.15) ? (0.5 * normalize(aNormal) + 0.5) : terrainColormap(zNorm);
  } else if (uColorMode == 3) {
    baseColor = vec3(aIntensity);
  } else if (uColorMode == 4) {
    baseColor = turboColormap(sNorm);
  } else if (uColorMode == 5) {
    baseColor = classPalette(aClass);
  } else if (uColorMode == 6) {
    baseColor = uLayerTint;
  }

  if (nLen > 0.15 && uColorMode != 2) {
    vec3 N = normalize(aNormal);
    vec3 L = normalize(vec3(0.45, 0.35, 0.82));
    float minDiff = (uPointAlpha < 0.99) ? 0.82 : 0.42;
    float diff = minDiff + (1.0 - minDiff) * abs(dot(N, L));
    baseColor *= diff;
  }

  vColor = baseColor;
}
)GLSL";

inline constexpr const char* kPointFrag = R"GLSL(
#version 330 core

in vec3 vColor;
in float vLogDepth;

layout(location = 0) out vec4 outColor;
layout(location = 1) out float outLogDepth;

uniform int uRoundSplats;
uniform float uPointAlpha;

void main() {
  vec2 c = gl_PointCoord - vec2(0.5);
  float r2 = dot(c, c);
  if (uRoundSplats != 0 && r2 > 0.25) {
    discard;
  }
  float alpha = clamp(uPointAlpha, 0.0, 1.0);
  if (alpha < 0.99) {
    float nr2 = clamp(r2 * 4.0, 0.0, 1.0);
    float soft = exp(-1.85 * nr2) * (1.0 - smoothstep(0.72, 1.0, nr2));
    alpha *= soft;
    if (alpha < 0.008) {
      discard;
    }
  }
  outColor = vec4(vColor, alpha);
  outLogDepth = vLogDepth;
}
)GLSL";

// ============================================================================
// 2. Screen-Space Eye-Dome Lighting (EDL) Composite Pass
// ============================================================================

inline constexpr const char* kEdlVert = R"GLSL(
#version 330 core

out vec2 vUv;

void main() {
  vec2 pos[3] = vec2[3](
      vec2(-1.0, -1.0),
      vec2( 3.0, -1.0),
      vec2(-1.0,  3.0));
  gl_Position = vec4(pos[gl_VertexID], 0.0, 1.0);
  vUv = 0.5 * (pos[gl_VertexID] + 1.0);
}
)GLSL";

inline constexpr const char* kEdlFrag = R"GLSL(
#version 330 core

in vec2 vUv;
out vec4 fragColor;

uniform sampler2D uColorTex;
uniform sampler2D uDepthTex;
uniform vec2 uTexelSize;
uniform float uEdlStrength;
uniform float uEdlRadius;
uniform int uEdlEnabled;

void main() {
  vec4 col = texture(uColorTex, vUv);
  float centerD = texture(uDepthTex, vUv).r;

  if (centerD < -500.0) {
    fragColor = vec4(col.rgb, 1.0);
    return;
  }

  if (uEdlEnabled == 0 || uEdlStrength <= 1e-4) {
    fragColor = vec4(col.rgb, 1.0);
    return;
  }

  const vec2 offsets[8] = vec2[8](
      vec2( 1.0,  0.0), vec2(-1.0,  0.0),
      vec2( 0.0,  1.0), vec2( 0.0, -1.0),
      vec2( 0.7071,  0.7071), vec2(-0.7071,  0.7071),
      vec2( 0.7071, -0.7071), vec2(-0.7071, -0.7071));

  float resp = 0.0;
  float count = 0.0;
  for (int i = 0; i < 8; ++i) {
    float nd = texture(uDepthTex, vUv + offsets[i] * uTexelSize * uEdlRadius).r;
    if (nd > -500.0) {
      resp += max(0.0, centerD - nd);
      count += 1.0;
    }
  }

  float shade = 1.0;
  if (count > 0.0) {
    float avg = resp / count;
    shade = exp(-avg * 45.0 * uEdlStrength);
  }
  fragColor = vec4(col.rgb * shade, 1.0);
}
)GLSL";

// ============================================================================
// 3. Triangle Mesh Shader (Multiple 2.5D / 3D Screened Poisson Meshes + Alpha)
// ============================================================================

inline constexpr const char* kMeshVert = R"GLSL(
#version 330 core

layout(location = 0) in vec3 aPos;
layout(location = 1) in vec3 aNormal;
layout(location = 2) in vec3 aColor;

uniform mat4 uView;
uniform mat4 uProj;

out vec3 vNormal;
out vec3 vColor;
out vec3 vViewPos;

void main() {
  vec4 vp = uView * vec4(aPos, 1.0);
  gl_Position = uProj * vp;
  vViewPos = vp.xyz;
  vNormal = aNormal;
  vColor = aColor;
}
)GLSL";

inline constexpr const char* kMeshFrag = R"GLSL(
#version 330 core

in vec3 vNormal;
in vec3 vColor;
in vec3 vViewPos;

uniform int uUseSolidColor;
uniform vec3 uSolidColor;
uniform float uAlpha;

out vec4 fragColor;

void main() {
  float nl = length(vNormal);
  vec3 N = (nl > 1e-5) ? (vNormal / nl) : vec3(0.0, 0.0, 1.0);
  vec3 L1 = normalize(vec3(0.45, 0.35, 0.82));
  vec3 L2 = normalize(vec3(-0.60, -0.40, 0.55));
  float d1 = abs(dot(N, L1));
  float d2 = abs(dot(N, L2));
  vec3 base = (uUseSolidColor != 0) ? uSolidColor : vColor;
  vec3 lit = base * (0.28 + 0.54 * d1 + 0.18 * d2);
  fragColor = vec4(lit, uAlpha);
}
)GLSL";

// ============================================================================
// 4. 3D Line & Overlay Shader (Grid, Axes, Multiple ROI Boxes, Multiple Plans)
// ============================================================================

inline constexpr const char* kLineVert = R"GLSL(
#version 330 core

layout(location = 0) in vec3 aPos;
layout(location = 1) in vec3 aColor;

uniform mat4 uMVP;

out vec3 vColor;

void main() {
  gl_Position = uMVP * vec4(aPos, 1.0);
  vColor = aColor;
}
)GLSL";

inline constexpr const char* kLineFrag = R"GLSL(
#version 330 core

in vec3 vColor;
out vec4 fragColor;

void main() {
  fragColor = vec4(vColor, 1.0);
}
)GLSL";

// ============================================================================
// 5. Terrain-Draped Autonomous Path Ribbon Shader (Tesla-Style Strip + Arrows)
//    loc 0: vec3  aPos   (world XYZ hugging ground normal)
//    loc 1: vec2  aUv    (u in [-1,+1] across width, v = cumulative arc meters)
//    loc 2: vec3  aColor (trajectory base RGB)
//    loc 3: float aWidth (physical strip width in meters)
//    Styles (uPathStyle):
//      0 = Tesla Strip + Chevrons  (luminous strip, glowing rails, '>' arrows)
//      1 = Wheel Tracks + Arrows   (vehicle-width dual tire lanes + '>' arrows)
//      2 = Luminous Neon Core      (high-contrast spine + soft halo + ticks)
//      3 = Dashed Line + Footprint (crisp dashed centerline + arrows + border)
// ============================================================================

inline constexpr const char* kRibbonVert = R"GLSL(
#version 330 core

layout(location = 0) in vec3 aPos;
layout(location = 1) in vec2 aUv;
layout(location = 2) in vec3 aColor;
layout(location = 3) in float aWidth;

uniform mat4 uMVP;

out vec2 vUv;
out vec3 vColor;
out float vWidth;

void main() {
  gl_Position = uMVP * vec4(aPos, 1.0);
  vUv = aUv;
  vColor = aColor;
  vWidth = aWidth;
}
)GLSL";

inline constexpr const char* kRibbonFrag = R"GLSL(
#version 330 core

in vec2 vUv;
in vec3 vColor;
in float vWidth;

uniform int uPathStyle;

out vec4 fragColor;

// Anti-aliased forward-pointing chevron '>' mask in ribbon UV coordinates.
float chevronMask(float au, float arc_m, float spacing_m, float max_u, float sweep, float thick) {
  float cell = fract(arc_m / spacing_m);
  // Forward tip at au=0, sweeping backward along -v as au increases toward max_u.
  float center = 0.68 - sweep * (au / max(max_u, 1e-4));
  // Wrap distance across periodic cell boundary so chevrons never clip.
  float d = abs(cell - center);
  d = min(d, 1.0 - d);
  float aa = max(fwidth(arc_m / spacing_m) * 1.25, 0.014);
  float band = 1.0 - smoothstep(thick - aa, thick + aa, d);
  float u_aa = max(fwidth(au) * 1.25, 0.02);
  float lateral = 1.0 - smoothstep(max_u - u_aa, max_u + u_aa, au);
  return band * lateral;
}

void main() {
  float au = abs(vUv.x);
  float v = vUv.y;
  float u_aa = max(fwidth(au) * 1.3, 0.018);

  // Bright luminous palette derived from trajectory color for crisp visibility over dense clouds.
  vec3 bright = mix(vColor, vec3(0.88, 0.96, 1.0), 0.28);
  vec3 rail_col = mix(vColor, vec3(1.0), 0.60);
  vec3 arrow_col = mix(vColor, vec3(1.0), 0.88);
  vec3 rim_col = vColor * 0.22;

  vec3 out_rgb = bright;
  float out_a = 0.0;

  if (uPathStyle == 0) {
    // Style 0: Tesla Autopilot / FSD terrain-draped luminous strip + side rails + '>' chevrons.
    float spacing = clamp(vWidth * 1.35, 1.8, 3.2);
    float chev = chevronMask(au, v, spacing, 0.66, 0.36, 0.085);

    // Subtle soft glow gradient brightest along center & glowing rails along outer sides.
    float body_mask = 1.0 - smoothstep(0.95 - u_aa, 0.99 + u_aa, au);
    float rail_mask = smoothstep(0.80 - u_aa, 0.85 + u_aa, au) *
                      (1.0 - smoothstep(0.93 - u_aa, 0.96 + u_aa, au));
    float rim_mask = smoothstep(0.93 - u_aa, 0.96 + u_aa, au) *
                     (1.0 - smoothstep(0.985 - u_aa, 1.00, au));

    float body_alpha = (0.48 + 0.14 * (1.0 - au * au)) * body_mask;
    out_rgb = bright;
    out_a = body_alpha;

    out_rgb = mix(out_rgb, rail_col, rail_mask * 0.95);
    out_a = max(out_a, rail_mask * 0.94);

    out_rgb = mix(out_rgb, rim_col, rim_mask * 0.85);
    out_a = max(out_a, rim_mask * 0.72);

    out_rgb = mix(out_rgb, arrow_col, chev);
    out_a = max(out_a, chev * 0.97);
  } else if (uPathStyle == 1) {
    // Style 1: Vehicle-width dual wheel tracks + clean translucent belly corridor + center '>' arrows.
    float spacing = clamp(vWidth * 1.45, 2.0, 3.4);
    float chev = chevronMask(au, v, spacing, 0.44, 0.30, 0.080);

    float track = smoothstep(0.62 - u_aa, 0.66 + u_aa, au) *
                  (1.0 - smoothstep(0.94 - u_aa, 0.98 + u_aa, au));
    float tread_phase = fract(v / 0.45);
    float tread = 0.86 + 0.14 * smoothstep(0.35, 0.55, tread_phase);
    float inner_fill = (1.0 - smoothstep(0.62 - u_aa, 0.66 + u_aa, au));
    float rim = smoothstep(0.94 - u_aa, 0.97 + u_aa, au) *
                (1.0 - smoothstep(0.985 - u_aa, 1.00, au));

    out_rgb = bright;
    out_a = inner_fill * 0.20;

    out_rgb = mix(out_rgb, rail_col * tread, track);
    out_a = max(out_a, track * 0.86);

    out_rgb = mix(out_rgb, rim_col, rim * 0.85);
    out_a = max(out_a, rim * 0.65);

    out_rgb = mix(out_rgb, arrow_col, chev);
    out_a = max(out_a, chev * 0.96);
  } else if (uPathStyle == 2) {
    // Style 2: Luminous neon core spine + soft colored halo + crisp direction ticks (great for 5-vehicle compare).
    float spacing = clamp(vWidth * 1.50, 2.0, 3.4);
    float chev = chevronMask(au, v, spacing, 0.52, 0.34, 0.075);

    float core = 1.0 - smoothstep(0.18 - u_aa, 0.28 + u_aa, au);
    float halo = exp(-au * au * 4.5) * (1.0 - smoothstep(0.88, 1.00, au));

    out_rgb = mix(vColor, arrow_col, core * 0.72);
    out_a = clamp(halo * 0.72 + core * 0.32, 0.0, 0.96);

    out_rgb = mix(out_rgb, vec3(1.0), chev * 0.88);
    out_a = max(out_a, chev * 0.96);
  } else {
    // Style 3: Tactical dashed centerline + bold '>' arrows + subtle outer vehicle-width border lines.
    float dash_period = 2.6;
    float dash_cell = fract(v / dash_period);
    float v_aa = max(fwidth(v / dash_period) * 1.25, 0.015);
    float dash_on = (1.0 - smoothstep(0.56 - v_aa, 0.56 + v_aa, dash_cell)) *
                    smoothstep(0.06 - v_aa, 0.06 + v_aa, dash_cell);
    float center_stripe = (1.0 - smoothstep(0.14 - u_aa, 0.18 + u_aa, au)) * dash_on;

    float chev = chevronMask(au, v - 0.15 * dash_period, dash_period, 0.52, 0.28, 0.082);
    float edge_line = smoothstep(0.90 - u_aa, 0.94 + u_aa, au) *
                      (1.0 - smoothstep(0.975 - u_aa, 1.00, au));

    out_rgb = bright;
    out_a = edge_line * 0.58;

    out_rgb = mix(out_rgb, rail_col, center_stripe);
    out_a = max(out_a, center_stripe * 0.94);

    out_rgb = mix(out_rgb, arrow_col, chev);
    out_a = max(out_a, chev * 0.97);
  }

  if (out_a < 0.02) {
    discard;
  }
  fragColor = vec4(out_rgb, out_a);
}
)GLSL";

}  // namespace tkp::studio::shaders
