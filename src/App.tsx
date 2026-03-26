/**
 * @license
 * SPDX-License-Identifier: Apache-2.0
 */

import React, { useState, useEffect, useMemo, useRef } from 'react';
import { Canvas, useFrame } from '@react-three/fiber';
import { OrbitControls, Grid, Trail, Html } from '@react-three/drei';
import { EffectComposer, Bloom } from '@react-three/postprocessing';
import * as THREE from 'three';
import { animate } from 'framer-motion';
import { Play, RotateCcw, Plus, Minus, X, ChevronDown, ChevronUp, Maximize2 } from 'lucide-react';
import * as math from 'mathjs';

const multiplyMatrices = (a: number[], b: number[]) => {
  const c = Array(9).fill(0);
  for (let i = 0; i < 3; i++) {
    for (let j = 0; j < 3; j++) {
      let sum = 0;
      for (let k = 0; k < 3; k++) {
        sum += a[i * 3 + k] * b[k * 3 + j];
      }
      c[i * 3 + j] = sum;
    }
  }
  return c;
};

const addMatrices = (a: number[], b: number[]) => {
  return a.map((val, i) => val + b[i]);
};

const subtractMatrices = (a: number[], b: number[]) => {
  return a.map((val, i) => val - b[i]);
};

const transposeMatrix = (a: number[]) => [
  a[0], a[3], a[6],
  a[1], a[4], a[7],
  a[2], a[5], a[8]
];

const invertMatrix = (m: number[]) => {
  const det = m[0] * (m[4] * m[8] - m[5] * m[7]) -
              m[1] * (m[3] * m[8] - m[5] * m[6]) +
              m[2] * (m[3] * m[7] - m[4] * m[6]);
  if (Math.abs(det) < 1e-5) return Array(9).fill(0);
  const invDet = 1 / det;
  return [
    (m[4] * m[8] - m[5] * m[7]) * invDet,
    (m[2] * m[7] - m[1] * m[8]) * invDet,
    (m[1] * m[5] - m[2] * m[4]) * invDet,
    (m[5] * m[6] - m[3] * m[8]) * invDet,
    (m[0] * m[8] - m[2] * m[6]) * invDet,
    (m[2] * m[3] - m[0] * m[5]) * invDet,
    (m[3] * m[7] - m[4] * m[6]) * invDet,
    (m[1] * m[6] - m[0] * m[8]) * invDet,
    (m[0] * m[4] - m[1] * m[3]) * invDet
  ];
};

const determinantMatrix = (m: number[]) => {
  return m[0] * (m[4] * m[8] - m[5] * m[7]) -
         m[1] * (m[3] * m[8] - m[5] * m[6]) +
         m[2] * (m[3] * m[7] - m[4] * m[6]);
};

const crossProductMatrices = (a: number[], b: number[]) => {
  return [
    a[3]*b[6] - a[6]*b[3], a[4]*b[7] - a[7]*b[4], a[5]*b[8] - a[8]*b[5],
    a[6]*b[0] - a[0]*b[6], a[7]*b[1] - a[1]*b[7], a[8]*b[2] - a[2]*b[8],
    a[0]*b[3] - a[3]*b[0], a[1]*b[4] - a[4]*b[1], a[2]*b[5] - a[5]*b[2]
  ];
};

const adjugateMatrix = (m: number[]) => {
  const c00 = m[4]*m[8] - m[5]*m[7];
  const c01 = -(m[3]*m[8] - m[5]*m[6]);
  const c02 = m[3]*m[7] - m[4]*m[6];
  const c10 = -(m[1]*m[8] - m[2]*m[7]);
  const c11 = m[0]*m[8] - m[2]*m[6];
  const c12 = -(m[0]*m[7] - m[1]*m[6]);
  const c20 = m[1]*m[5] - m[2]*m[4];
  const c21 = -(m[0]*m[5] - m[2]*m[3]);
  const c22 = m[0]*m[4] - m[1]*m[3];
  return [
    c00, c10, c20,
    c01, c11, c21,
    c02, c12, c22
  ];
};

const rankMatrix = (m: number[]) => {
  if (Math.abs(determinantMatrix(m)) > 1e-5) return 3;
  if (adjugateMatrix(m).some(v => Math.abs(v) > 1e-5)) return 2;
  if (m.every(v => Math.abs(v) < 1e-5)) return 0;
  return 1;
};

const powerMatrix = (m: number[], n: number) => {
  if (n === 0) return [1,0,0, 0,1,0, 0,0,1];
  let res = [...m];
  for (let i = 1; i < n; i++) {
    res = multiplyMatrices(res, m);
  }
  return res;
};

const eigenMatrix = (m: number[]) => {
  try {
    const mat = [
      [m[0], m[1], m[2]],
      [m[3], m[4], m[5]],
      [m[6], m[7], m[8]]
    ];
    const ans = math.eigs(mat);
    return { values: ans.values, eigenvectors: ans.eigenvectors };
  } catch (e) {
    console.error(e);
    return null;
  }
};

type Operation = 'multiply' | 'add' | 'subtract' | 'transpose' | 'invert' | 'determinant' | 'cross' | 'adjugate' | 'rank' | 'power' | 'eigen';

const CustomArrow = ({ start, end, color, thickness = 0.05, bloom = false, progress = 1, trail = false, label = '', arrowhead = true }: any) => {
  const vecStart = useMemo(() => new THREE.Vector3(...start), [start]);
  const vecEnd = useMemo(() => new THREE.Vector3(...end), [end]);
  const dir = useMemo(() => vecEnd.clone().sub(vecStart), [vecStart, vecEnd]);
  const fullLength = dir.length();
  
  const quaternion = useMemo(() => {
    const q = new THREE.Quaternion();
    if (fullLength > 0) {
      // Safely align the cylinder's default Y-axis to the direction vector
      q.setFromUnitVectors(new THREE.Vector3(0, 1, 0), dir.clone().normalize());
    }
    return q;
  }, [dir, fullLength]);

  if (fullLength === 0 || progress === 0) return null;
  
  const length = fullLength * progress;
  
  const headLength = arrowhead ? Math.min(thickness * 6, length * 0.5) : 0;
  const headWidth = thickness * 3;
  const shaftLength = length - headLength;

  return (
    <group position={vecStart} quaternion={quaternion}>
      {shaftLength > 0 && (
        <mesh position={[0, shaftLength / 2, 0]}>
          <cylinderGeometry args={[thickness, thickness, shaftLength, 8]} />
          <meshStandardMaterial color={color} emissive={bloom ? color : 'black'} emissiveIntensity={bloom ? 2 : 0} toneMapped={false} transparent opacity={0.8} />
        </mesh>
      )}
      {arrowhead && headLength > 0 && (
        <mesh position={[0, shaftLength + headLength / 2, 0]}>
          <coneGeometry args={[headWidth, headLength, 8]} />
          <meshStandardMaterial color={color} emissive={bloom ? color : 'black'} emissiveIntensity={bloom ? 2 : 0} toneMapped={false} />
        </mesh>
      )}
      
      <group position={[0, length, 0]}>
        {bloom && trail && (
          <Trail
            width={thickness * 8}
            color={color}
            length={30}
            decay={1.5}
            local={false}
          >
            <mesh>
              <sphereGeometry args={[0.01]} />
              <meshBasicMaterial transparent opacity={0} />
            </mesh>
          </Trail>
        )}
        {label && progress === 1 && (
          <Html distanceFactor={15} center>
            <div className="text-[10px] font-mono px-1.5 py-0.5 rounded bg-black/80 text-white border border-white/20 backdrop-blur-sm whitespace-nowrap select-none pointer-events-none" style={{ color: bloom ? color : 'white', borderColor: bloom ? color : 'rgba(255,255,255,0.2)' }}>
              {label}
            </div>
          </Html>
        )}
      </group>
    </group>
  );
};

const MatrixCube = ({ matrix, color, opacity = 0.2, bloom = false, progress = 1, showEdges = true }: any) => {
  const groupRef = useRef<THREE.Group>(null);
  
  useFrame(() => {
    if (groupRef.current) {
      const m = new THREE.Matrix4().set(
        matrix[0], matrix[1], matrix[2], 0,
        matrix[3], matrix[4], matrix[5], 0,
        matrix[6], matrix[7], matrix[8], 0,
        0, 0, 0, 1
      );
      groupRef.current.matrixAutoUpdate = false;
      groupRef.current.matrix.copy(m);
    }
  });

  const baseGeom = useMemo(() => new THREE.BoxGeometry(1, 1, 1), []);
  const edgesGeom = useMemo(() => new THREE.EdgesGeometry(baseGeom), [baseGeom]);

  if (progress === 0) return null;

  return (
    <group ref={groupRef}>
      <mesh position={[0.5, 0.5, 0.5]} geometry={baseGeom}>
        <meshStandardMaterial 
          color={color} 
          transparent 
          opacity={opacity * progress} 
          emissive={bloom ? color : 'black'}
          emissiveIntensity={bloom ? 1 : 0}
          toneMapped={false}
          side={THREE.DoubleSide}
          depthWrite={false}
        />
      </mesh>
      {showEdges && (
        <lineSegments position={[0.5, 0.5, 0.5]} geometry={edgesGeom}>
          <lineBasicMaterial 
            color={color} 
            toneMapped={false}
            transparent
            opacity={(bloom ? 1 : 0.5) * progress}
          />
        </lineSegments>
      )}
    </group>
  );
};

const CubeEdges = ({ matrix, color, progress, bloom, trail }: any) => {
  const getCols = (mat: number[]) => [
    [mat[0], mat[3], mat[6]],
    [mat[1], mat[4], mat[7]],
    [mat[2], mat[5], mat[8]]
  ];
  const cols = getCols(matrix);
  const v0 = [0, 0, 0];
  const v1 = cols[0];
  const v2 = cols[1];
  const v3 = cols[2];
  
  const add = (a: number[], b: number[]) => [a[0]+b[0], a[1]+b[1], a[2]+b[2]];
  
  const v12 = add(v1, v2);
  const v23 = add(v2, v3);
  const v31 = add(v3, v1);
  const v123 = add(v12, v3);

  const edges = useMemo(() => [
    // from origin (group 0)
    { start: v0, end: v1, label: 'C1', group: 0 },
    { start: v0, end: v2, label: 'C2', group: 0 },
    { start: v0, end: v3, label: 'C3', group: 0 },
    // from basis (group 1)
    { start: v1, end: v12, group: 1 },
    { start: v2, end: v12, group: 1 },
    { start: v2, end: v23, group: 1 },
    { start: v3, end: v23, group: 1 },
    { start: v3, end: v31, group: 1 },
    { start: v1, end: v31, group: 1 },
    // to opposite corner (group 2)
    { start: v12, end: v123, group: 2 },
    { start: v23, end: v123, group: 2 },
    { start: v31, end: v123, group: 2 }
  ], [matrix]);

  return (
    <group>
      {edges.map((edge, i) => {
        let edgeProgress = 0;
        if (edge.group === 0) edgeProgress = Math.min(1, Math.max(0, progress * 3));
        else if (edge.group === 1) edgeProgress = Math.min(1, Math.max(0, (progress - 0.3333) * 3));
        else if (edge.group === 2) edgeProgress = Math.min(1, Math.max(0, (progress - 0.6666) * 3));

        return (
          <CustomArrow 
            key={i}
            start={edge.start}
            end={edge.end}
            color={color}
            thickness={0.04}
            bloom={bloom}
            progress={edgeProgress}
            trail={trail}
            label={progress === 1 ? (edge.label || '') : ''}
            arrowhead={!!edge.label}
          />
        );
      })}
    </group>
  );
};

const MatrixVisualizer = ({ a, b, c, step, progress, operation, eigenResult }: any) => {
  const isUnary = ['transpose', 'invert', 'determinant', 'adjugate', 'rank', 'power', 'eigen'].includes(operation);
  const getCols = (mat: number[]) => [
    [mat[0], mat[3], mat[6]],
    [mat[1], mat[4], mat[7]],
    [mat[2], mat[5], mat[8]]
  ];
  
  const colsA = getCols(a);
  const colsB = isUnary ? [] : getCols(b);
  
  return (
    <group>
      {/* Show A and B */}
      {(step === 'input' || step === 'animating' || step === 'result') && (
        <>
          <MatrixCube matrix={a} color="#ffffff" opacity={0.15} progress={1} showEdges={true} />
          {!isUnary && <MatrixCube matrix={b} color="#888888" opacity={0.25} progress={1} showEdges={true} />}
          {colsA.map((col, i) => (
            <CustomArrow key={`a-${i}`} start={[0,0,0]} end={col} color="#ffffff" thickness={0.04} progress={1} label={`A${i+1}`} />
          ))}
          {!isUnary && colsB.map((col, i) => (
            <CustomArrow key={`b-${i}`} start={[0,0,0]} end={col} color="#888888" thickness={0.04} progress={1} label={`B${i+1}`} />
          ))}
        </>
      )}
      
      {/* Show C with animation and bloom */}
      {operation !== 'eigen' && (step === 'animating' || step === 'result') && (
        <>
          <MatrixCube 
            matrix={c} 
            color="#ffaa00" 
            opacity={0.15} 
            bloom={true} 
            progress={step === 'result' ? 1 : Math.max(0, (progress - 0.8) * 5)} 
            showEdges={false}
          />
          <CubeEdges 
            matrix={c} 
            color="#ffaa00" 
            progress={step === 'result' ? 1 : progress} 
            bloom={true} 
            trail={step === 'animating'} 
          />
        </>
      )}

      {/* Show Eigenvectors */}
      {operation === 'eigen' && eigenResult && eigenResult.eigenvectors && (step === 'animating' || step === 'result') && (
        <>
          {(() => {
            const vecs = eigenResult.eigenvectors;
            const vals = eigenResult.values.toArray ? eigenResult.values.toArray() : eigenResult.values;
            return vals.map((val: any, i: number) => {
              const vecArr = vecs[i]?.vector;
              const compArr = vecArr?.toArray ? vecArr.toArray() : vecArr;
              if (!compArr) return null;
              
              const getReal = (v: any) => typeof v === 'number' ? v : (v?.re || 0);
              const end = [getReal(compArr[0]), getReal(compArr[1]), getReal(compArr[2])];
              
              // Also draw the transformed eigenvector (λv) to show the scaling
              const lambda = getReal(val);
              const scaledEnd = [end[0] * lambda, end[1] * lambda, end[2] * lambda];
              
              // Check if eigenvalue is complex
              const isComplex = typeof val !== 'number' && val.im !== undefined && Math.abs(val.im) > 1e-10;

              return (
                <group key={`eigen-${i}`}>
                  <CustomArrow 
                    start={[0,0,0]} 
                    end={end} 
                    color={isComplex ? "#0088ff" : "#00ffff"} 
                    thickness={0.05} 
                    progress={1} 
                    label={isComplex ? `Re(v${i+1})` : `v${i+1}`} 
                  />
                  <CustomArrow 
                    start={[0,0,0]} 
                    end={scaledEnd} 
                    color={isComplex ? "#ff0088" : "#ffaa00"} 
                    thickness={0.08} 
                    progress={step === 'result' ? 1 : progress} 
                    label={isComplex ? `Re(λ${i+1}v${i+1})` : `λ${i+1}v${i+1}`} 
                  />
                </group>
              );
            });
          })()}
        </>
      )}
    </group>
  );
};

const NumberCell = ({ value, onChange, min = -9, max = 9 }: any) => {
  return (
    <div className="relative group w-12 h-12 hover:z-10">
      <input
        type="text"
        value={value}
        onChange={(e) => {
          const val = e.target.value;
          if (val === '' || val === '-') {
            onChange(val);
            return;
          }
          const num = parseInt(val);
          if (!isNaN(num) && num >= min && num <= max) {
            onChange(num);
          }
        }}
        onBlur={(e) => {
          if (e.target.value === '' || e.target.value === '-') {
            onChange(0);
          }
        }}
        onKeyDown={(e) => {
          if (e.key === 'ArrowUp') {
            e.preventDefault();
            const num = parseInt(value as string) || 0;
            if (num < max) onChange(num + 1);
          } else if (e.key === 'ArrowDown') {
            e.preventDefault();
            const num = parseInt(value as string) || 0;
            if (num > min) onChange(num - 1);
          }
        }}
        className="w-full h-full text-center bg-white/5 text-white border border-white/10 rounded-lg font-mono text-lg focus:outline-none focus:border-orange-500 focus:bg-orange-500/10 transition-all pr-4"
      />
      <div className="absolute right-0 top-0 bottom-0 flex flex-col justify-center opacity-0 group-hover:opacity-100 transition-opacity z-10">
        <button 
          type="button"
          onMouseDown={(e) => { e.preventDefault(); const num = parseInt(value as string) || 0; if (num < max) onChange(num + 1); }}
          className="text-white/40 hover:text-white text-[10px] h-1/2 w-5 flex items-center justify-center cursor-pointer"
        >▲</button>
        <button 
          type="button"
          onMouseDown={(e) => { e.preventDefault(); const num = parseInt(value as string) || 0; if (num > min) onChange(num - 1); }}
          className="text-white/40 hover:text-white text-[10px] h-1/2 w-5 flex items-center justify-center cursor-pointer"
        >▼</button>
      </div>
    </div>
  );
};

const MatrixInput = ({ value, onChange, label, color }: any) => {
  return (
    <div className="flex flex-col items-center">
      <div className="text-xs tracking-widest mb-3 font-medium" style={{ color }}>{label}</div>
      <div className="grid grid-cols-3 gap-2 p-3 bg-black/40 backdrop-blur-md border border-white/10 rounded-xl shadow-2xl">
        {value.map((v: number | string, i: number) => (
          <NumberCell
            key={i}
            value={v}
            min={-9}
            max={9}
            onChange={(newVal: number | string) => {
              const newArr = [...value];
              newArr[i] = newVal;
              onChange(newArr);
            }}
          />
        ))}
      </div>
    </div>
  );
};

const MatrixDisplay = ({ value, label, color }: any) => {
  return (
    <div className="flex flex-col items-center animate-in fade-in slide-in-from-bottom-4 duration-700">
      <div className="text-xs tracking-widest mb-3 font-medium" style={{ color }}>{label}</div>
      <div className="grid grid-cols-3 gap-2 p-3 bg-orange-500/10 backdrop-blur-md border border-orange-500/30 rounded-xl shadow-[0_0_30px_rgba(255,170,0,0.2)]">
        {value.map((v: number, i: number) => {
          const displayVal = Number.isInteger(v) ? v : parseFloat(v.toFixed(2));
          return (
            <div
              key={i}
              className="w-10 h-10 flex items-center justify-center bg-black/50 text-orange-400 border border-orange-500/20 rounded-lg font-mono text-sm"
              title={v.toString()}
            >
              {displayVal}
            </div>
          );
        })}
      </div>
    </div>
  );
};

const ScalarDisplay = ({ value, label, color }: any) => {
  const displayVal = Number.isInteger(value) ? value : parseFloat(value.toFixed(2));
  return (
    <div className="flex flex-col items-center animate-in fade-in slide-in-from-bottom-4 duration-700">
      <div className="text-xs tracking-widest mb-3 font-medium" style={{ color }}>{label}</div>
      <div className="p-3 bg-orange-500/10 backdrop-blur-md border border-orange-500/30 rounded-xl shadow-[0_0_30px_rgba(255,170,0,0.2)]">
        <div
          className="w-24 h-10 flex items-center justify-center bg-black/50 text-orange-400 border border-orange-500/20 rounded-lg font-mono text-lg"
          title={value?.toString()}
        >
          {displayVal}
        </div>
      </div>
    </div>
  );
};

const EigenDisplay = ({ data, color }: any) => {
  if (!data) return <div className="text-red-400 text-sm">Complex or invalid eigenvalues</div>;
  
  const formatVal = (v: any) => {
    if (typeof v === 'number') return <span className="text-orange-300">{v.toFixed(2)}</span>;
    if (v.re !== undefined) {
      if (Math.abs(v.im) < 1e-10) return <span className="text-orange-300">{v.re.toFixed(2)}</span>;
      return (
        <span className="flex items-center justify-center whitespace-nowrap">
          <span className="text-orange-300">{v.re.toFixed(2)}</span>
          <span className="text-white/40 mx-0.5">{v.im >= 0 ? '+' : '-'}</span>
          <span className="text-cyan-400">{Math.abs(v.im).toFixed(2)}i</span>
        </span>
      );
    }
    return String(v);
  };

  const vecs = data.eigenvectors;
  const vals = data.values.toArray ? data.values.toArray() : data.values;

  return (
    <div className="flex flex-col items-center animate-in fade-in slide-in-from-bottom-4 duration-700">
      <div className="text-xs tracking-widest mb-3 font-medium" style={{ color }}>EIGENVALUES & VECTORS</div>
      <div className="flex flex-wrap justify-center gap-4">
        {vals.map((val: any, i: number) => {
          const vecArr = vecs[i]?.vector;
          const compArr = vecArr?.toArray ? vecArr.toArray() : vecArr;
          
          // Check if eigenvalue is complex
          const isComplex = typeof val !== 'number' && val.im !== undefined && Math.abs(val.im) > 1e-10;
          
          return (
            <div key={i} className={`flex flex-col items-center p-3 backdrop-blur-md border rounded-xl shadow-[0_0_30px_rgba(255,170,0,0.2)] ${isComplex ? 'bg-cyan-900/20 border-cyan-500/30' : 'bg-orange-500/10 border-orange-500/30'}`}>
              <div className="font-mono mb-2 text-sm flex items-center gap-2">
                <span className={isComplex ? "text-cyan-400" : "text-orange-400"}>λ =</span> 
                {formatVal(val)}
              </div>
              <div className="grid grid-rows-3 gap-1">
                {[0, 1, 2].map((j: number) => (
                  <div key={j} className="w-28 h-8 flex items-center justify-center bg-black/50 border border-white/10 rounded font-mono text-[10px] overflow-hidden px-1">
                    {compArr && compArr[j] !== undefined ? formatVal(compArr[j]) : <span className="text-orange-300">0.00</span>}
                  </div>
                ))}
              </div>
            </div>
          );
        })}
      </div>
    </div>
  );
};

// ─── Operation button helper ────────────────────────────────────────────────
const OPT_BUTTONS: { op: Operation; label: React.ReactNode; title: string }[] = [
  { op: 'multiply',    label: <X size={18} />,                                          title: 'Multiply' },
  { op: 'add',         label: <Plus size={18} />,                                        title: 'Add' },
  { op: 'subtract',    label: <Minus size={18} />,                                       title: 'Subtract' },
  { op: 'transpose',   label: <span className="font-serif italic font-bold text-base">T</span>,    title: 'Transpose' },
  { op: 'invert',      label: <span className="font-serif italic font-bold text-sm">−1</span>,    title: 'Invert' },
  { op: 'determinant', label: <span className="font-serif italic font-bold text-sm">|A|</span>,   title: 'Determinant' },
  { op: 'cross',       label: <span className="font-serif italic font-bold text-base">×</span>,   title: 'Cross Product' },
  { op: 'adjugate',    label: <span className="font-serif italic font-bold text-xs">Adj</span>,   title: 'Adjugate' },
  { op: 'rank',        label: <span className="font-serif italic font-bold text-xs">Rk</span>,    title: 'Rank' },
  { op: 'power',       label: <span className="font-serif italic font-bold text-xs">Aⁿ</span>,    title: 'Matrix Power' },
  { op: 'eigen',       label: <span className="font-serif italic font-bold text-xs">λv</span>,    title: 'Eigen' },
];

// ─── Mobile Matrix Input (larger tap targets) ────────────────────────────────
const MobileMatrixInput = ({ value, onChange, label, color, disabled = false }: any) => (
  <div className={`flex flex-col items-center transition-opacity duration-300 ${disabled ? 'opacity-30 pointer-events-none' : ''}`}>
    <div className="text-xs tracking-widest mb-2 font-semibold" style={{ color }}>{label}</div>
    <div className="grid grid-cols-3 gap-2 p-3 bg-black/50 backdrop-blur-md border border-white/10 rounded-2xl">
      {value.map((v: number | string, i: number) => (
        <input
          key={i}
          type="number"
          inputMode="numeric"
          value={v}
          onChange={(e) => {
            const val = e.target.value;
            const newArr = [...value];
            if (val === '' || val === '-') { newArr[i] = val; onChange(newArr); return; }
            const num = parseInt(val);
            if (!isNaN(num) && num >= -99 && num <= 99) { newArr[i] = num; onChange(newArr); }
          }}
          onBlur={(e) => {
            if (e.target.value === '' || e.target.value === '-') {
              const newArr = [...value]; newArr[i] = 0; onChange(newArr);
            }
          }}
          className="w-14 h-14 text-center bg-white/5 text-white border border-white/10 rounded-xl font-mono text-lg focus:outline-none focus:border-orange-500 focus:bg-orange-500/10 transition-all appearance-none [&::-webkit-inner-spin-button]:appearance-none [&::-webkit-outer-spin-button]:appearance-none"
        />
      ))}
    </div>
  </div>
);

export default function App() {
  const [matrixA, setMatrixA] = useState([1, 2, 2, 2, 1, 2, 2, 2, 1]);
  const [matrixB, setMatrixB] = useState([3, 0, 0, 0, 3, 0, 0, 0, 3]);
  const [matrixC, setMatrixC] = useState(Array(9).fill(0));

  const [operation, setOperation] = useState<Operation>('multiply');
  const [step, setStep] = useState<'input' | 'animating' | 'result'>('input');
  const [progress, setProgress] = useState(0);
  const [scalarResult, setScalarResult] = useState<number | null>(null);
  const [powerN, setPowerN] = useState<number | string>(2);
  const [eigenResult, setEigenResult] = useState<any>(null);

  // Mobile bottom-sheet state
  const [sheetOpen, setSheetOpen] = useState(true);
  const touchStartY = useRef(0);

  const handleSheetDragStart = (e: React.TouchEvent) => {
    touchStartY.current = e.touches[0].clientY;
  };
  const handleSheetDragEnd = (e: React.TouchEvent) => {
    const delta = e.changedTouches[0].clientY - touchStartY.current;
    if (delta > 50) setSheetOpen(false);
    else if (delta < -50) setSheetOpen(true);
  };

  const cleanA = useMemo(() => matrixA.map(v => typeof v === 'number' ? v : 0), [matrixA]);
  const cleanB = useMemo(() => matrixB.map(v => typeof v === 'number' ? v : 0), [matrixB]);

  const isUnary = ['transpose', 'invert', 'determinant', 'adjugate', 'rank', 'power', 'eigen'].includes(operation);

  useEffect(() => {
    setScalarResult(null);
    setEigenResult(null);
    if (operation === 'multiply')     setMatrixC(multiplyMatrices(cleanA, cleanB));
    else if (operation === 'add')     setMatrixC(addMatrices(cleanA, cleanB));
    else if (operation === 'subtract')setMatrixC(subtractMatrices(cleanA, cleanB));
    else if (operation === 'transpose')setMatrixC(transposeMatrix(cleanA));
    else if (operation === 'invert')  setMatrixC(invertMatrix(cleanA));
    else if (operation === 'determinant') { setScalarResult(determinantMatrix(cleanA)); setMatrixC(cleanA); }
    else if (operation === 'cross')   setMatrixC(crossProductMatrices(cleanA, cleanB));
    else if (operation === 'adjugate')setMatrixC(adjugateMatrix(cleanA));
    else if (operation === 'rank')    { setScalarResult(rankMatrix(cleanA)); setMatrixC(cleanA); }
    else if (operation === 'power')   { const p = typeof powerN === 'number' ? powerN : 1; setMatrixC(powerMatrix(cleanA, p)); }
    else if (operation === 'eigen')   { setEigenResult(eigenMatrix(cleanA)); setMatrixC(cleanA); }
  }, [cleanA, cleanB, operation, powerN]);

  const handleOpChange = (op: Operation) => {
    if (op === 'eigen') setMatrixA([1, 2, 2, 2, 1, 2, 2, 2, 1]);
    setOperation(op);
    setStep('input');
    setProgress(0);
  };

  const handleCalculate = () => {
    if (step === 'animating') return;
    setSheetOpen(false); // collapse → watch the 3D animation full-screen
    setStep('animating');
    setProgress(0);
    animate(0, 1, {
      duration: 2.5,
      ease: 'easeInOut',
      onUpdate: (v) => setProgress(v),
      onComplete: () => { setStep('result'); setSheetOpen(true); }, // re-open for result
    });
  };

  const handleReset = () => { setStep('input'); setProgress(0); setSheetOpen(true); };

  // ── Shared Canvas ────────────────────────────────────────────────────────────
  const canvas3d = (
    <Canvas camera={{ position: [12, 8, 12], fov: 45 }} style={{ width: '100%', height: '100%' }}>
      <color attach="background" args={['#050505']} />
      <ambientLight intensity={0.5} />
      <directionalLight position={[10, 10, 10]} intensity={1} />
      <Grid infiniteGrid fadeDistance={50} sectionColor="#333" cellColor="#111" />
      <axesHelper args={[10]} />
      <MatrixVisualizer a={cleanA} b={cleanB} c={matrixC} step={step} progress={progress} operation={operation} eigenResult={eigenResult} />
      <EffectComposer>
        <Bloom luminanceThreshold={0.4} mipmapBlur intensity={1.0} />
      </EffectComposer>
      <OrbitControls makeDefault enablePan enableZoom enableRotate />
    </Canvas>
  );

  // ── Operation buttons row ────────────────────────────────────────────────────
  const opButtons = (
    <div className="flex flex-wrap gap-2 justify-center">
      {OPT_BUTTONS.map(({ op, label, title }) => (
        <button
          key={op}
          onClick={() => handleOpChange(op)}
          title={title}
          className={`w-11 h-11 rounded-full flex items-center justify-center transition-all duration-300 select-none
            ${operation === op
              ? 'bg-orange-500 text-white shadow-[0_0_15px_rgba(255,170,0,0.5)]'
              : 'bg-white/8 text-white/50 hover:bg-white/15 hover:text-white active:bg-orange-500/60'}`}
        >
          {label}
        </button>
      ))}
    </div>
  );

  // ── Power N input ────────────────────────────────────────────────────────────
  const powerInput = operation === 'power' && (
    <div className="flex items-center justify-center gap-3 bg-black/30 px-4 py-2 rounded-xl border border-white/10">
      <span className="text-white/60 text-sm font-mono">n =</span>
      <input
        type="number"
        inputMode="numeric"
        min={1} max={10}
        value={powerN}
        onChange={(e) => {
          const val = e.target.value;
          if (val === '') { setPowerN(''); return; }
          const num = parseInt(val);
          if (!isNaN(num) && num >= 1 && num <= 10) setPowerN(num);
        }}
        onBlur={() => { if (powerN === '') setPowerN(1); }}
        className="w-16 h-10 text-center bg-white/5 text-white border border-white/10 rounded-lg font-mono text-base focus:outline-none focus:border-orange-500 appearance-none [&::-webkit-inner-spin-button]:appearance-none [&::-webkit-outer-spin-button]:appearance-none"
      />
    </div>
  );

  // ── Result area ──────────────────────────────────────────────────────────────
  const resultArea = step === 'result' && (
    <div className="flex flex-col items-center gap-4 w-full animate-in fade-in slide-in-from-bottom-4 duration-500">
      {operation === 'eigen' ? (
        <EigenDisplay data={eigenResult} color="#ffaa00" />
      ) : operation === 'determinant' || operation === 'rank' ? (
        <ScalarDisplay label="RESULT (ORANGE)" value={scalarResult} color="#ffaa00" />
      ) : (
        <MatrixDisplay label="RESULT C (ORANGE)" value={matrixC} color="#ffaa00" />
      )}
    </div>
  );

  // ── Calculate / Reset button ─────────────────────────────────────────────────
  const actionButton = step === 'result' ? (
    <button
      onClick={handleReset}
      className="flex items-center justify-center gap-2 w-full py-4 border border-white/30 text-white rounded-2xl font-bold tracking-wider hover:bg-white/10 active:bg-white/20 transition-colors bg-black/50"
    >
      <RotateCcw size={18} /> RESET
    </button>
  ) : (
    <button
      onClick={handleCalculate}
      disabled={step === 'animating'}
      className={`flex items-center justify-center gap-2 w-full py-4 rounded-2xl font-bold tracking-wider transition-all duration-300
        ${step === 'animating'
          ? 'bg-white/10 text-white/50 cursor-not-allowed'
          : 'bg-white text-black hover:bg-orange-500 hover:text-white shadow-[0_0_20px_rgba(255,255,255,0.2)] hover:shadow-[0_0_30px_rgba(255,170,0,0.5)] active:bg-orange-600'}`}
    >
      <Play size={18} />
      {step === 'animating' ? 'CALCULATING…' : 'CALCULATE'}
    </button>
  );

  // ════════════════════════════════════════════════════════════════════════════
  // DESKTOP layout (md+)
  // ════════════════════════════════════════════════════════════════════════════
  const desktopUI = (
    <div className="hidden md:flex w-full h-screen bg-[#050505] text-white overflow-hidden relative font-sans">
      {/* 3D Canvas fills entire background */}
      <div className="absolute inset-0 z-0">{canvas3d}</div>

      {/* UI Overlay */}
      <div className="absolute top-0 left-0 w-full h-full pointer-events-none z-10 p-8 flex">
        <div className="flex flex-col gap-8 pointer-events-auto max-w-fit">
          <div>
            <h1 className="text-3xl font-light tracking-widest mb-2">OPERATION<span className="font-bold">MATRIX</span></h1>
            <p className="text-white/50 text-sm tracking-wider">3X3 MATRIX VISUALIZATION</p>
          </div>

          <div className="flex flex-col items-center bg-black/20 backdrop-blur-sm border border-white/5 p-6 rounded-2xl">
            <div className="flex items-center gap-6">
              <MatrixInput
                label="MATRIX A (WHITE)" value={matrixA} color="#ffffff"
                onChange={(v: number[]) => { setMatrixA(v); setStep('input'); setProgress(0); }}
              />

              <div className="flex flex-col items-center gap-3">
                <div className="flex flex-wrap justify-center w-40 gap-2 mt-6">{opButtons}</div>
                {powerInput}
              </div>

              <div className={`transition-all duration-500 ${isUnary ? 'opacity-20 pointer-events-none grayscale' : ''}`}>
                <MatrixInput
                  label="MATRIX B (GRAY)" value={matrixB} color="#aaaaaa"
                  onChange={(v: number[]) => { setMatrixB(v); setStep('input'); setProgress(0); }}
                />
              </div>
            </div>

            <div className="w-full h-px bg-white/10 my-6" />

            <div className="flex flex-col items-center gap-6 w-full">
              {resultArea}
              {actionButton}
            </div>
          </div>
        </div>
      </div>

      <div className="absolute bottom-6 right-8 z-20 text-white/30 text-sm tracking-widest font-light pointer-events-none">Shahnab</div>
    </div>
  );

  // ════════════════════════════════════════════════════════════════════════════
  // MOBILE layout (< md)  — full-screen canvas + bottom sheet
  // ════════════════════════════════════════════════════════════════════════════
  const mobileUI = (
    <div className="md:hidden fixed inset-0 bg-[#050505] text-white font-sans overflow-hidden">

      {/* ── Full-screen 3D Canvas ── always in background ── */}
      <div className="absolute inset-0 z-0">{canvas3d}</div>

      {/* ── Header gradient overlay ── */}
      <div className="absolute top-0 left-0 right-0 z-10 px-5 pt-6 pb-10 bg-gradient-to-b from-black/80 to-transparent pointer-events-none select-none">
        <h1 className="text-2xl font-light tracking-widest">OPERATION<span className="font-bold">MATRIX</span></h1>
        <p className="text-white/40 text-[11px] tracking-widest mt-0.5">3×3 MATRIX VISUALIZATION</p>
      </div>

      {/* ── 3D mode hint + open-sheet button (when sheet is closed) ── */}
      <div
        className={`absolute bottom-20 left-0 right-0 z-10 flex flex-col items-center gap-3 pointer-events-none transition-opacity duration-500 ${sheetOpen ? 'opacity-0' : 'opacity-100'}`}
      >
        <p className="text-white/25 text-[10px] tracking-widest">PINCH · DRAG · ROTATE</p>
      </div>

      {/* ── Animating pulse ring when calculating ── */}
      {step === 'animating' && !sheetOpen && (
        <div className="absolute top-1/2 left-1/2 -translate-x-1/2 -translate-y-1/2 z-10 pointer-events-none">
          <div className="w-24 h-24 rounded-full border border-orange-500/30 animate-ping" />
        </div>
      )}

      {/* ── Bottom Sheet ── */}
      <div
        className="absolute bottom-0 left-0 right-0 z-30 flex flex-col"
        style={{
          transform: sheetOpen ? 'translateY(0)' : 'translateY(calc(100% - 68px))',
          transition: 'transform 0.42s cubic-bezier(0.32, 0.72, 0, 1)',
          maxHeight: '88vh',
        }}
      >
        {/* Glass background — full sheet height */}
        <div className="flex-1 flex flex-col bg-black/85 backdrop-blur-2xl rounded-t-3xl border-t border-x border-white/8 overflow-hidden">

          {/* Drag handle strip — swipe up/down anywhere on this strip */}
          <div
            className="shrink-0 flex flex-col items-center pt-3 pb-2 cursor-grab select-none touch-none"
            onTouchStart={handleSheetDragStart}
            onTouchEnd={handleSheetDragEnd}
            onClick={() => setSheetOpen(o => !o)}
          >
            <div className="w-9 h-1 rounded-full bg-white/20 mb-2" />
            <div className="flex items-center justify-between w-full px-5">
              <span className="text-white/40 text-[10px] tracking-widest font-medium">
                {sheetOpen ? (step === 'result' ? 'RESULT' : 'CONFIGURE') : 'TAP TO CONFIGURE'}
              </span>
              <div className="text-white/30">
                {sheetOpen ? <ChevronDown size={16} /> : <ChevronUp size={16} />}
              </div>
            </div>
          </div>

          {/* Scrollable sheet content */}
          <div
            className={`overflow-y-auto overscroll-contain px-4 pb-8 pt-2 flex flex-col gap-4 transition-opacity duration-300 ${sheetOpen ? 'opacity-100' : 'opacity-0 pointer-events-none'}`}
            style={{ WebkitOverflowScrolling: 'touch' } as any}
          >
            {/* Operation selector */}
            <div className="bg-white/[0.03] border border-white/8 rounded-2xl p-4">
              <p className="text-white/35 text-[10px] tracking-widest mb-3 text-center">OPERATION</p>
              {opButtons}
              {powerInput && <div className="mt-3 flex justify-center">{powerInput}</div>}
            </div>

            {/* Matrix inputs */}
            <div className="bg-white/[0.03] border border-white/8 rounded-2xl p-4">
              <p className="text-white/35 text-[10px] tracking-widest mb-4 text-center">INPUTS</p>
              <div className="flex flex-col gap-5 items-center">
                <MobileMatrixInput
                  label="MATRIX A (WHITE)" value={matrixA} color="#ffffff"
                  onChange={(v: number[]) => { setMatrixA(v); setStep('input'); setProgress(0); }}
                />
                {!isUnary && (
                  <MobileMatrixInput
                    label="MATRIX B (GRAY)" value={matrixB} color="#aaaaaa"
                    onChange={(v: number[]) => { setMatrixB(v); setStep('input'); setProgress(0); }}
                  />
                )}
              </div>
            </div>

            {/* Result */}
            {step === 'result' && (
              <div className="bg-orange-500/[0.07] border border-orange-500/25 rounded-2xl p-4 animate-in fade-in slide-in-from-bottom-2 duration-500">
                <p className="text-orange-400/60 text-[10px] tracking-widest mb-4 text-center">RESULT</p>
                {operation === 'eigen' ? (
                  <EigenDisplay data={eigenResult} color="#ffaa00" />
                ) : operation === 'determinant' || operation === 'rank' ? (
                  <ScalarDisplay label="RESULT (ORANGE)" value={scalarResult} color="#ffaa00" />
                ) : (
                  <MatrixDisplay label="RESULT C (ORANGE)" value={matrixC} color="#ffaa00" />
                )}
              </div>
            )}

            {/* Action button */}
            <div>
              {step === 'result' ? (
                <button
                  onClick={handleReset}
                  className="flex items-center justify-center gap-2 w-full py-4 border border-white/20 text-white rounded-2xl font-bold tracking-wider bg-black/40 active:bg-white/10 transition-colors"
                >
                  <RotateCcw size={18} /> RESET
                </button>
              ) : (
                <button
                  onClick={handleCalculate}
                  disabled={step === 'animating'}
                  className={`flex items-center justify-center gap-2 w-full py-4 rounded-2xl font-bold tracking-wider transition-all duration-300
                    ${step === 'animating'
                      ? 'bg-white/10 text-white/50 cursor-not-allowed'
                      : 'bg-white text-black active:bg-orange-500 active:text-white shadow-[0_0_20px_rgba(255,255,255,0.15)]'}`}
                >
                  <Play size={18} />
                  {step === 'animating' ? 'CALCULATING…' : 'CALCULATE'}
                </button>
              )}
            </div>

            <p className="text-center text-white/15 text-[10px] tracking-widest">Shahnab</p>
          </div>

        </div>
      </div>

      {/* ── Explore 3D floating button (visible when sheet is collapsed) ── */}
      <button
        onClick={() => setSheetOpen(true)}
        className={`absolute bottom-20 right-4 z-20 flex items-center gap-1.5 px-4 py-2.5 bg-orange-500/90 text-white text-xs font-bold tracking-wider rounded-2xl shadow-[0_0_20px_rgba(255,170,0,0.4)] transition-all duration-500 ${sheetOpen ? 'opacity-0 pointer-events-none translate-y-2' : 'opacity-100 translate-y-0'}`}
      >
        <Maximize2 size={13} /> CONFIGURE
      </button>

    </div>
  );

  return (
    <>
      {desktopUI}
      {mobileUI}
    </>
  );
}

