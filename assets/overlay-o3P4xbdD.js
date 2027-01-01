import{J as e,M as t,X as n,on as r}from"./stage-CUrhz_0s.js";var i=`
uniform mat3 place;
uniform float nearer;
varying vec2 at;
varying vec3 facing;
void main() {
  at = (place * vec3(uv, 1.0)).xy;
  facing = normalMatrix * normal;
  vec4 eye = modelViewMatrix * vec4(position, 1.0);
  gl_Position = projectionMatrix * eye;
  // Drawn where it is, but counted as closer: the splats of a surface lie on both sides of it.
  eye.z = min(eye.z + nearer, 0.1 * eye.z);
  vec4 close = projectionMatrix * eye;
  gl_Position.z = close.z / close.w * gl_Position.w;
}`,a=`
uniform sampler2D map;
uniform int look;
varying vec2 at;
varying vec3 facing;
void main() {
  float light = 0.3 + 0.6 * abs(dot(normalize(facing), normalize(vec3(-0.5, 0.6, 0.7))));
  gl_FragColor = look == 0 ? vec4(texture2D(map, at).rgb, 1.0) : look == 1 ? vec4(vec3(light), 1.0) : vec4(1.0, 1.0, 1.0, 0.2);
}`,o=class{group=new t;passes={lit:[],clay:[],wire:[],hidden:[]};constructor(t,o,s,c){o.updateMatrixWorld(!0);for(let o of t){let t=o.material.map?.clone()??null;t&&(t.colorSpace=``),t?.updateMatrix();let l=(c,l,u,d)=>{let f=new n(o.geometry,new r({uniforms:{map:{value:t},place:{value:t?.matrix??new e},nearer:{value:u},look:{value:l}},vertexShader:i,fragmentShader:a,side:2,...d}));return f.matrixAutoUpdate=!1,f.matrix.multiplyMatrices(s,o.matrixWorld),f.frustumCulled=!1,this.passes[c].push(f),this.group.add(f),f};l(`lit`,0,c,{}),l(`clay`,1,c,{}),l(`hidden`,1,0,{colorWrite:!1,transparent:!0}).renderOrder=1,l(`wire`,2,.2*c,{wireframe:!0,transparent:!0,depthWrite:!1}).renderOrder=2}this.show(null)}show(e){for(let[t,n]of Object.entries(this.passes))for(let r of n)r.visible=t===e||t===`hidden`&&e===`wire`}dispose(){for(let e of Object.values(this.passes).flat()){let t=e.material;t.uniforms.map.value?.dispose(),t.dispose(),e.geometry.dispose()}}};export{o as Overlay};