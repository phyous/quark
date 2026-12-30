// Copyright 2023 DeepMind Technologies Limited
//
// Upstream portions licensed under the Apache License, Version 2.0.
// See NOTICE.md and hardware/cad/upstream/LICENSE.
//
// Modified for Quark. This subset of MuJoCo MJX runs in Metal and C++.

// metal-mjx physics core.
//
// One call advances ONE environment. The same source compiles as a Metal
// kernel body (float, one GPU thread per environment) and as plain C++ on
// the CPU (float or double) for testing against MuJoCo.
//
// It is a port of the MuJoCo MJX pipeline (Apache-2.0, Copyright DeepMind
// Technologies Limited) for the feature set listed in model.py: kinematic
// trees of free and hinge joints, position actuators, joint limits, dof
// friction loss, plane-vs-convex-mesh contacts with pyramidal friction
// cones, the Newton solver and the Euler integrator.
//
// A generated prelude (model.py) defines the sizes (NBODY, NV, ...) and the
// model constants as arrays before this file is included.
//
// What differs per environment comes in one row of a parameter buffer, `par`.
// For the reference loops in this file that is the full parameter row
// (model.py param_values; the P_* offsets are in the prelude). The generated
// step reads a row of live scalars instead (gen.py Live): only what differs
// within the batch of environments it was generated for.

#ifdef __METAL_VERSION__
#define TP thread
#define FN static
#define PARP device const real*
#define R_SQRT(x) sqrt(x)
#define R_ABS(x) fabs(x)
#define R_MIN(a, b) min(a, b)
#define R_MAX(a, b) max(a, b)
#define R_POW(a, b) pow(a, b)
#define R_SIN(x) sin(x)
#define R_COS(x) cos(x)
#define R_EXP(x) exp(x)
#else
#define TP
#define FN static inline
#define PARP const real*
#define R_SQRT(x) std::sqrt(x)
#define R_ABS(x) std::fabs(x)
#define R_MIN(a, b) ((a) < (b) ? (a) : (b))
#define R_MAX(a, b) ((a) > (b) ? (a) : (b))
#define R_POW(a, b) std::pow(a, b)
#define R_SIN(x) std::sin(x)
#define R_COS(x) std::cos(x)
#define R_EXP(x) std::exp(x)
#endif

#define K(x) ((real)(x))
#define MJ_MINVAL K(1e-15)
#define MJ_MINIMP K(0.0001)
#define MJ_MAXIMP K(0.9999)

// Contact points of a foot-floor pair: four against the plane (MJX plane_convex), then NTC against what lies
// on the floor (collide_terrain; NTC is 0 for a flat floor). They share the pair's dof chain and contact
// parameters; a terrain point has its own contact frame (w.ter_frame).
#define NPC (4 + NTC)
#define NTCS (NTC > 0 ? NTC : 1)
#define NCON (NPAIR * NPC)
#define NCROW (NCON * 4)
#define NMMS (NMM > 0 ? NMM : 1)   // array sizes for mesh-vs-mesh pairs (at least 1)
#define NMCON (NMMS * 4)
#define NMROW (NMCON * 4)

struct Work {
  // state
  real qpos[NQ]; real qvel[NV]; real ctrl[NU]; real warm[NV];
  real gravity[3];  // this environment's gravity, for the sensor stage
  real frictionloss[NV];  // friction loss of each dof this step (reference loops)
  // the servo model's state (model.py ServoParams; used when SERVO is defined): supply volts, state of
  // charge when the count of joules began, joules drawn since, winding heat since it was last cleared (J),
  // each servo's winding temperature (C) and the load through its gearbox at the last step (N m)
  real srv_v; real srv_soc0; real srv_joules; real srv_heat; real srv_temp[NU]; real srv_gear[NU];
  real srv_scale[NU];  // what supply and winding temperature leave of each servo this step (reference loops)
  // position stage
  real xpos[NBODY * 3]; real xquat[NBODY * 4]; real xmat[NBODY * 9];
  real xipos[NBODY * 3];
  real xanchor[NJNT * 3]; real xaxis[NJNT * 3];
  real subtree_com[NBODY * 3];
  real cinert[NBODY * 10]; real crb[NBODY * 10];
  real cdof[NV * 6]; real cdof_dot[NV * 6];
  real M[NM]; real H[NM];  // packed: row i holds M(i, i), M(i, parent(i)), ... up to the root
  // the same per motion axis, written by the generated code (see gen.Axes): motion vectors, their
  // time derivatives, and the inertia matrix over axes without armature
  real cdofA[NAX * 6]; real cdof_dotA[NAX * 6]; real MA[NMA];
  // velocity / force stage
  real cvel[NBODY * 6]; real cacc[NBODY * 6]; real cfrc[NBODY * 6];
  real qfrc_bias[NV]; real qfrc_smooth[NV]; real qacc_smooth[NV]; real qacc[NV];
  real act_force[NU];
  // contacts and constraints
  real con_dist[NCON]; real con_pos[NCON * 3];
  real ter_frame[NPAIR * NTCS * 9];  // contact frames (normal, two tangents) of the terrain points
  // constraint rows that can act this step
  real fr_aref[NFRIC];                                    // dof friction loss (always present)
  real la_s[NLIM]; real la_D[NLIM]; real la_aref[NLIM];   // joint limits (all zero for a joint inside its range)
  int pair_act[NPAIR]; int con_act[NCON]; real con_D[NCON];                        // penetrating contact points
  real con_g[NCROW * 6]; real con_aref[NCROW];            // their four pyramid rows, as wrenches (see make_constraint)
  // mesh-vs-mesh contacts between two moving bodies (the two feet)
  real mm_dist[NMCON]; real mm_pos[NMCON * 3]; real mm_n[NMMS * 3];
  int mm_any[NMMS]; int mm_act[NMCON]; real mm_D[NMCON]; real mm_g[NMROW * 6]; real mm_aref[NMROW];
  // solver
  real Ma[NV]; real grad[NV]; real search[NV]; real mv[NV];
};

// ---------------------------------------------------------------- math

FN void quat_mul(TP real* r, TP const real* a, TP const real* b) {
  real w = a[0] * b[0] - a[1] * b[1] - a[2] * b[2] - a[3] * b[3];
  real x = a[0] * b[1] + a[1] * b[0] + a[2] * b[3] - a[3] * b[2];
  real y = a[0] * b[2] - a[1] * b[3] + a[2] * b[0] + a[3] * b[1];
  real z = a[0] * b[3] + a[1] * b[2] - a[2] * b[1] + a[3] * b[0];
  r[0] = w; r[1] = x; r[2] = y; r[3] = z;
}

// r = rotate v by unit quaternion q
FN void quat_rot(TP real* r, TP const real* q, TP const real* v) {
  real s = q[0];
  real ux = q[1], uy = q[2], uz = q[3];
  real d = ux * v[0] + uy * v[1] + uz * v[2];
  real uu = ux * ux + uy * uy + uz * uz;
  real cx = uy * v[2] - uz * v[1];
  real cy = uz * v[0] - ux * v[2];
  real cz = ux * v[1] - uy * v[0];
  real rx = K(2) * d * ux + (s * s - uu) * v[0] + K(2) * s * cx;
  real ry = K(2) * d * uy + (s * s - uu) * v[1] + K(2) * s * cy;
  real rz = K(2) * d * uz + (s * s - uu) * v[2] + K(2) * s * cz;
  r[0] = rx; r[1] = ry; r[2] = rz;
}

FN void quat_to_mat(TP real* m, TP const real* q) {  // row-major 3x3
  real q00 = q[0] * q[0], q01 = q[0] * q[1], q02 = q[0] * q[2], q03 = q[0] * q[3];
  real q11 = q[1] * q[1], q12 = q[1] * q[2], q13 = q[1] * q[3];
  real q22 = q[2] * q[2], q23 = q[2] * q[3], q33 = q[3] * q[3];
  m[0] = q00 + q11 - q22 - q33; m[1] = K(2) * (q12 - q03); m[2] = K(2) * (q13 + q02);
  m[3] = K(2) * (q12 + q03); m[4] = q00 - q11 + q22 - q33; m[5] = K(2) * (q23 - q01);
  m[6] = K(2) * (q13 - q02); m[7] = K(2) * (q23 + q01); m[8] = q00 - q11 - q22 + q33;
}

FN void cross3(TP real* r, TP const real* a, TP const real* b) {
  real x = a[1] * b[2] - a[2] * b[1];
  real y = a[2] * b[0] - a[0] * b[2];
  real z = a[0] * b[1] - a[1] * b[0];
  r[0] = x; r[1] = y; r[2] = z;
}

FN real dot3(TP const real* a, TP const real* b) { return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]; }

// MJX math.normalize: x / (n + 1e-6 * (n == 0))
FN real normalize_n(TP real* x, int n) {
  real s = K(0);
  for (int i = 0; i < n; i++) s += x[i] * x[i];
  real nrm = R_SQRT(s);
  real den = nrm + (nrm == K(0) ? K(1e-6) : K(0));
  for (int i = 0; i < n; i++) x[i] = x[i] / den;
  return nrm;
}

// spatial inertia (10 numbers, MuJoCo cinert layout) times motion vector
FN void mul_inert_vec(TP real* res, TP const real* i, TP const real* v) {
  real r0 = i[0] * v[0] + i[3] * v[1] + i[4] * v[2] - i[8] * v[4] + i[7] * v[5];
  real r1 = i[3] * v[0] + i[1] * v[1] + i[5] * v[2] + i[8] * v[3] - i[6] * v[5];
  real r2 = i[4] * v[0] + i[5] * v[1] + i[2] * v[2] - i[7] * v[3] + i[6] * v[4];
  real r3 = i[8] * v[1] - i[7] * v[2] + i[9] * v[3];
  real r4 = i[6] * v[2] - i[8] * v[0] + i[9] * v[4];
  real r5 = i[7] * v[0] - i[6] * v[1] + i[9] * v[5];
  res[0] = r0; res[1] = r1; res[2] = r2; res[3] = r3; res[4] = r4; res[5] = r5;
}

FN void motion_cross(TP real* res, TP const real* vel, TP const real* v) {
  real a[3], b[3], c[3];
  cross3(a, vel, v);          // w x w'
  cross3(b, vel, v + 3);      // w x v'
  cross3(c, vel + 3, v);      // v x w'
  res[0] = a[0]; res[1] = a[1]; res[2] = a[2];
  res[3] = b[0] + c[0]; res[4] = b[1] + c[1]; res[5] = b[2] + c[2];
}

FN void force_cross(TP real* res, TP const real* vel, TP const real* f) {
  real a[3], b[3], c[3];
  cross3(a, vel, f);          // w x torque
  cross3(b, vel + 3, f + 3);  // v x force
  cross3(c, vel, f + 3);      // w x force
  res[0] = a[0] + b[0]; res[1] = a[1] + b[1]; res[2] = a[2] + b[2];
  res[3] = c[0]; res[4] = c[1]; res[5] = c[2];
}

// The joint-space inertia matrix (and the Newton Hessian, which has the same
// sparsity) is stored like MuJoCo's qM: only entries (i, j) with j an ancestor
// of i (or i itself) exist, row i starting at dof_Madr[i].
//
// The robot's structure is fixed, so model.py generates the sparse linear
// algebra as straight-line code with constant indices (loops and index
// lookups are what a GPU thread is slowest at):
//
//   factor_m(A, Ainv)       in-place L'DL factorization (MuJoCo mj_factorM); Ainv = 1 / diagonal
//   solve_m(A, Ainv, x)     x <- inv(A) x                (MuJoCo mj_solveLD)
//   mul_m(M, res, v)        res = M v
//   chain_dot6(p, cdof, v, out6)   out6 = sum over the dof chain of pair p's body of cdof[d] * v[d]
//   chain_add_t(p, cdof, w6, res)  res[d] -= cdof[d] . w6 for the same dofs
//   chain_hess(p, cdof, W, H)      H += C' W C (C = the chain's cdof columns, W 6x6), inside the packed sparsity
/*GENERATED_LINALG*/

// ------------------------------------------------------ position stage

FN void fwd_position(TP Work& w, PARP par) {
  // kinematics
  for (int k = 0; k < 3; k++) w.xpos[k] = K(0);
  w.xquat[0] = K(1); w.xquat[1] = K(0); w.xquat[2] = K(0); w.xquat[3] = K(0);
  for (int b = 1; b < NBODY; b++) {
    int pb = body_parent[b];
    real pos[3], quat[4], t3[3], bq[4];
    for (int k = 0; k < 3; k++) t3[k] = body_pos[b * 3 + k];
    quat_rot(pos, w.xquat + pb * 4, t3);
    for (int k = 0; k < 3; k++) pos[k] += w.xpos[pb * 3 + k];
    for (int k = 0; k < 4; k++) bq[k] = body_quat[b * 4 + k];
    quat_mul(quat, w.xquat + pb * 4, bq);
    for (int jj = 0; jj < body_jntnum[b]; jj++) {
      int j = body_jntadr[b] + jj;
      int qa = jnt_qposadr[j];
      if (jnt_type[j] == 0) {  // free
        for (int k = 0; k < 3; k++) w.xanchor[j * 3 + k] = w.qpos[qa + k];
        w.xaxis[j * 3] = K(0); w.xaxis[j * 3 + 1] = K(0); w.xaxis[j * 3 + 2] = K(1);
        for (int k = 0; k < 3; k++) pos[k] = w.qpos[qa + k];
        for (int k = 0; k < 4; k++) quat[k] = w.qpos[qa + 3 + k];
        normalize_n(quat, 4);
        for (int k = 0; k < 4; k++) w.qpos[qa + 3 + k] = quat[k];
      } else {  // hinge
        real jp[3], ja[3], qloc[4], q2[4], off[3];
        for (int k = 0; k < 3; k++) { jp[k] = jnt_pos[j * 3 + k]; ja[k] = jnt_axis[j * 3 + k]; }
        quat_rot(t3, quat, jp);
        for (int k = 0; k < 3; k++) w.xanchor[j * 3 + k] = t3[k] + pos[k];
        quat_rot(t3, quat, ja);
        for (int k = 0; k < 3; k++) w.xaxis[j * 3 + k] = t3[k];
        real hang = K(0.5) * (w.qpos[qa] - par[P_QPOS0 + qa]);
        real s = R_SIN(hang);
        qloc[0] = R_COS(hang); qloc[1] = ja[0] * s; qloc[2] = ja[1] * s; qloc[3] = ja[2] * s;
        quat_mul(q2, quat, qloc);
        for (int k = 0; k < 4; k++) quat[k] = q2[k];
        quat_rot(off, quat, jp);
        for (int k = 0; k < 3; k++) pos[k] = w.xanchor[j * 3 + k] - off[k];
      }
    }
    for (int k = 0; k < 3; k++) w.xpos[b * 3 + k] = pos[k];
    for (int k = 0; k < 4; k++) w.xquat[b * 4 + k] = quat[k];
    quat_to_mat(w.xmat + b * 9, quat);
    real ip[3];
    for (int k = 0; k < 3; k++) ip[k] = par[P_BODY_IPOS + b * 3 + k];
    quat_rot(t3, quat, ip);
    for (int k = 0; k < 3; k++) w.xipos[b * 3 + k] = pos[k] + t3[k];
  }

  // subtree centre of mass (crb is used as scratch: [0..2] mass*pos, [3] mass)
  for (int b = 0; b < NBODY; b++) {
    real m = b == 0 ? K(0) : par[P_BODY_MASS + b];
    for (int k = 0; k < 3; k++) w.crb[b * 10 + k] = b == 0 ? K(0) : m * w.xipos[b * 3 + k];
    w.crb[b * 10 + 3] = m;
  }
  for (int b = NBODY - 1; b >= 1; b--) {
    int pb = body_parent[b];
    for (int k = 0; k < 4; k++) w.crb[pb * 10 + k] += w.crb[b * 10 + k];
  }
  for (int b = 1; b < NBODY; b++) {
    real m = w.crb[b * 10 + 3];
    for (int k = 0; k < 3; k++)
      w.subtree_com[b * 3 + k] = m < MJ_MINVAL ? w.xipos[b * 3 + k] : w.crb[b * 10 + k] / R_MAX(m, MJ_MINVAL);
  }
  for (int k = 0; k < 3; k++) w.subtree_com[k] = K(0);

  // body inertia in the frame centred at the root's subtree com
  for (int k = 0; k < 10; k++) w.cinert[k] = K(0);
  for (int b = 1; b < NBODY; b++) {
    // the body's inertia tensor about its centre of mass (per environment: xx, yy, zz, xy, xz, yz in
    // the body frame) turned into the world frame: R I R'
    TP real* R = w.xmat + b * 9;
    real I0 = par[P_BODY_INERTIA + b * 6], I1 = par[P_BODY_INERTIA + b * 6 + 1], I2 = par[P_BODY_INERTIA + b * 6 + 2];
    real I3 = par[P_BODY_INERTIA + b * 6 + 3], I4 = par[P_BODY_INERTIA + b * 6 + 4], I5 = par[P_BODY_INERTIA + b * 6 + 5];
    real T[9];
    for (int i = 0; i < 3; i++) {
      T[i * 3] = R[i * 3] * I0 + R[i * 3 + 1] * I3 + R[i * 3 + 2] * I4;
      T[i * 3 + 1] = R[i * 3] * I3 + R[i * 3 + 1] * I1 + R[i * 3 + 2] * I5;
      T[i * 3 + 2] = R[i * 3] * I4 + R[i * 3 + 1] * I5 + R[i * 3 + 2] * I2;
    }
    real off[3];
    int root = body_rootid[b];
    for (int k = 0; k < 3; k++) off[k] = w.xipos[b * 3 + k] - w.subtree_com[root * 3 + k];
    real m = par[P_BODY_MASS + b];
    real oo = off[0] * off[0] + off[1] * off[1] + off[2] * off[2];
    TP real* c = w.cinert + b * 10;
    c[0] = T[0] * R[0] + T[1] * R[1] + T[2] * R[2] + m * (oo - off[0] * off[0]);
    c[1] = T[3] * R[3] + T[4] * R[4] + T[5] * R[5] + m * (oo - off[1] * off[1]);
    c[2] = T[6] * R[6] + T[7] * R[7] + T[8] * R[8] + m * (oo - off[2] * off[2]);
    c[3] = T[0] * R[3] + T[1] * R[4] + T[2] * R[5] - m * off[0] * off[1];
    c[4] = T[0] * R[6] + T[1] * R[7] + T[2] * R[8] - m * off[0] * off[2];
    c[5] = T[3] * R[6] + T[4] * R[7] + T[5] * R[8] - m * off[1] * off[2];
    c[6] = m * off[0]; c[7] = m * off[1]; c[8] = m * off[2]; c[9] = m;
  }

  // motion axes of each dof in the same frame
  for (int j = 0; j < NJNT; j++) {
    int b = jnt_bodyid[j];
    int da = jnt_dofadr[j];
    int root = body_rootid[b];
    real off[3];
    for (int k = 0; k < 3; k++) off[k] = w.subtree_com[root * 3 + k] - w.xanchor[j * 3 + k];
    if (jnt_type[j] == 0) {
      for (int i = 0; i < 3; i++) {
        for (int k = 0; k < 6; k++) w.cdof[(da + i) * 6 + k] = K(0);
        w.cdof[(da + i) * 6 + 3 + i] = K(1);
        real ax[3], cr[3];
        for (int k = 0; k < 3; k++) ax[k] = w.xmat[b * 9 + k * 3 + i];  // body axis i in world
        cross3(cr, ax, off);
        for (int k = 0; k < 3; k++) { w.cdof[(da + 3 + i) * 6 + k] = ax[k]; w.cdof[(da + 3 + i) * 6 + 3 + k] = cr[k]; }
      }
    } else {
      real cr[3];
      cross3(cr, w.xaxis + j * 3, off);
      for (int k = 0; k < 3; k++) { w.cdof[da * 6 + k] = w.xaxis[j * 3 + k]; w.cdof[da * 6 + 3 + k] = cr[k]; }
    }
  }

  // composite rigid body inertia and the joint-space inertia matrix
  for (int i = 0; i < NBODY * 10; i++) w.crb[i] = w.cinert[i];
  for (int b = NBODY - 1; b >= 1; b--) {
    int pb = body_parent[b];
    if (pb > 0)
      for (int k = 0; k < 10; k++) w.crb[pb * 10 + k] += w.crb[b * 10 + k];
  }
  for (int i = 0; i < NV; i++) {
    real buf[6];
    mul_inert_vec(buf, w.crb + dof_bodyid[i] * 10, w.cdof + i * 6);
    int a = dof_Madr[i];
    int j = i;
    while (j >= 0) {
      real s = K(0);
      for (int k = 0; k < 6; k++) s += w.cdof[j * 6 + k] * buf[k];
      w.M[a++] = s;
      j = dof_parentid[j];
    }
    w.M[dof_Madr[i]] += par[P_ARMATURE + i];
  }
}

// ------------------------------------------------------ velocity stage

FN void fwd_velocity(TP Work& w, PARP par) {
  for (int k = 0; k < 6; k++) w.cvel[k] = K(0);
  for (int b = 1; b < NBODY; b++) {
    int pb = body_parent[b];
    real cvel[6];
    for (int k = 0; k < 6; k++) cvel[k] = w.cvel[pb * 6 + k];
    for (int jj = 0; jj < body_jntnum[b]; jj++) {
      int j = body_jntadr[b] + jj;
      int da = jnt_dofadr[j];
      if (jnt_type[j] == 0) {
        for (int i = 0; i < 3; i++) {
          for (int k = 0; k < 6; k++) { w.cdof_dot[(da + i) * 6 + k] = K(0); cvel[k] += w.cdof[(da + i) * 6 + k] * w.qvel[da + i]; }
        }
        for (int i = 3; i < 6; i++) motion_cross(w.cdof_dot + (da + i) * 6, cvel, w.cdof + (da + i) * 6);
        for (int i = 3; i < 6; i++)
          for (int k = 0; k < 6; k++) cvel[k] += w.cdof[(da + i) * 6 + k] * w.qvel[da + i];
      } else {
        motion_cross(w.cdof_dot + da * 6, cvel, w.cdof + da * 6);
        for (int k = 0; k < 6; k++) cvel[k] += w.cdof[da * 6 + k] * w.qvel[da];
      }
    }
    for (int k = 0; k < 6; k++) w.cvel[b * 6 + k] = cvel[k];
  }

  // bias forces: recursive Newton-Euler with zero joint acceleration
  for (int k = 0; k < 3; k++) { w.gravity[k] = par[P_GRAVITY + k]; w.cacc[k] = K(0); w.cacc[3 + k] = -w.gravity[k]; }
  for (int k = 0; k < 6; k++) w.cfrc[k] = K(0);
  for (int b = 1; b < NBODY; b++) {
    int pb = body_parent[b];
    real cacc[6], t1[6], t2[6];
    for (int k = 0; k < 6; k++) cacc[k] = w.cacc[pb * 6 + k];
    for (int i = 0; i < body_dofnum[b]; i++) {
      int d = body_dofadr[b] + i;
      for (int k = 0; k < 6; k++) cacc[k] += w.cdof_dot[d * 6 + k] * w.qvel[d];
    }
    for (int k = 0; k < 6; k++) w.cacc[b * 6 + k] = cacc[k];
    mul_inert_vec(t1, w.cinert + b * 10, cacc);
    mul_inert_vec(t2, w.cinert + b * 10, w.cvel + b * 6);
    force_cross(w.cfrc + b * 6, w.cvel + b * 6, t2);
    for (int k = 0; k < 6; k++) w.cfrc[b * 6 + k] += t1[k];
  }
  for (int b = NBODY - 1; b >= 1; b--) {
    int pb = body_parent[b];
    if (pb > 0)
      for (int k = 0; k < 6; k++) w.cfrc[pb * 6 + k] += w.cfrc[b * 6 + k];
  }
  for (int d = 0; d < NV; d++) {
    real s = K(0);
    for (int k = 0; k < 6; k++) s += w.cdof[d * 6 + k] * w.cfrc[dof_bodyid[d] * 6 + k];
    w.qfrc_bias[d] = s;
  }
}

// ---------------------------------------- the servo in the loop
//
// model.py ServoParams. Reference implementation; the generated step (gen_solve.py) computes the same
// from the scalars it already has.

// open-circuit volts of the pack at a state of charge (linear between the table's points)
FN real ocv_volts(real soc) {
  real x = R_MIN(R_MAX(soc, K(0)), K(1)) * K(OCV_N - 1);
  int i = (int)x;
  if (i > OCV_N - 2) i = OCV_N - 2;
  return ocv_table[i] + (x - (real)i) * (ocv_table[i + 1] - ocv_table[i]);
}

#ifdef SERVO
#define SRV(k) par[P_SERVO + (k)]

// Before the forces: each servo's strength under this supply voltage and winding temperature, and its
// gearbox friction for the load it carried at the last step. Call after make_constraint.
FN void servo_pre(TP Work& w, PARP par) {
  for (int a = 0; a < NU; a++) {
    int d = act_dofadr[a];
    w.srv_scale[a] = (w.srv_v / SRV(12)) / (K(1) + SRV_COPPER * (w.srv_temp[a] - K(25)));
    real fl = par[P_FRICTIONLOSS + d] + SRV(0) * w.srv_gear[a];
    if (SRV(1) != K(0) || SRV(2) != K(0))  // Stribeck: more friction near standstill
      fl += R_EXP(-R_POW(R_ABS(w.qvel[d] / SRV(3)), SRV(4))) * (SRV(1) + SRV(2) * w.srv_gear[a]);
    w.frictionloss[d] = fl;
  }
}

// After the solve: the load through each gearbox, the current each winding drew, the heat it made, and
// what that does to the supply.
FN void servo_post(TP Work& w, PARP par) {
  real Mq[NV];
  mul_m(w.M, Mq, w.qacc);
  real watts = K(0), heat = K(0), V = w.srv_v;
  for (int a = 0; a < NU; a++) {
    int d = act_dofadr[a], i = act_fric[a];
    real qc = Mq[d] - w.qfrc_smooth[d];  // all constraint forces on the dof
    real ff = K(0);                      // of which its own friction row's
    if (i >= 0) {
      real x = w.qacc[d] - w.fr_aref[i], f = w.frictionloss[d], rf = fric_R[i] * f;
      ff = (f > K(0) && x <= -rf) ? f : ((f > K(0) && x >= rf) ? -f : -fric_D[i] * x);
    }
    // the windings' torque: the joint's damping is the motor's back-EMF (quark-duck parts.py)
    real motor = act_gear[a] * w.act_force[a] - par[P_DAMPING + d] * w.qvel[d];
    real external = -w.qfrc_bias[d] + qc - ff;
    w.srv_gear[a] = R_ABS(external - motor);
    real T = w.srv_temp[a], r = SRV(6) * (K(1) + SRV_COPPER * (T - K(25)));
    real amps = R_MIN(R_ABS(motor) / SRV(5), V / r);  // a winding cannot draw more than the supply pushes through it
    real h = amps * amps * r;
    watts += h + R_MAX(motor * w.qvel[d], K(0));
    heat += h;
    w.srv_temp[a] = T + opt_timestep * (h - (T - SRV(10)) / SRV(8)) / SRV(9);
  }
  watts += SRV(11);
  real soc = w.srv_soc0 - w.srv_joules / (K(3600) * SRV(13));
  w.srv_v = R_MAX(ocv_volts(soc) - watts / R_MAX(V, K(1)) * SRV(7), K(0));
  w.srv_joules += watts * opt_timestep;
  w.srv_heat += heat * opt_timestep;
}
#endif

// ---------------------------------------- actuation and smooth dynamics

FN void fwd_acceleration(TP Work& w, PARP par) {
  for (int d = 0; d < NV; d++) w.qfrc_smooth[d] = -par[P_DAMPING + d] * w.qvel[d] - w.qfrc_bias[d];
  for (int a = 0; a < NU; a++) {
    real c = w.ctrl[a];
    if (act_ctrllimited[a]) c = R_MIN(R_MAX(c, act_ctrlrange[a * 2]), act_ctrlrange[a * 2 + 1]);
    real len_ = act_gear[a] * w.qpos[act_qposadr[a]];
    real velocity = act_gear[a] * w.qvel[act_dofadr[a]];
#ifdef SERVO
    real sc = w.srv_scale[a];
#else
    real sc = K(1);
#endif
    real f = sc * (par[P_KP + a] * c + par[P_ACT_B1 + a] * len_ + par[P_ACT_B2 + a] * velocity) + act_bias0[a];
    if (act_forcelimited[a]) f = R_MIN(R_MAX(f, sc * par[P_FRC_RANGE + a * 2]), sc * par[P_FRC_RANGE + a * 2 + 1]);
    w.act_force[a] = f;
    w.qfrc_smooth[act_dofadr[a]] += act_gear[a] * f;
  }
  real hinv[NV];
  for (int i = 0; i < NM; i++) w.H[i] = w.M[i];
  factor_m(w.H, hinv);
  for (int d = 0; d < NV; d++) w.qacc_smooth[d] = w.qfrc_smooth[d];
  solve_m(w.H, hinv, w.qacc_smooth);
}

// ------------------------------------------------------------ terrain
//
// What lies on the floor (terrain.py): sphere caps (toys), capsules lying in the floor (door strips) and rugs.
// Each foot gets up to NTC contact points with them, after its four plane points. `ter` is the shared data (a
// grid over a repeating tile of floor whose cells list the shapes a foot centred there could touch, then the
// shapes); `tenv` is this environment's row: how far each shape stands proud of its floor (0: absent), then
// the thickness of its rugs.
//
// A sphere is tested against the foot's convex hull itself, not against its vertices (which miss a toy under
// the middle of the sole) or its bounding box (which is 8 mm too deep at the duck's bevelled rim).
#if NTC > 0
#ifdef __METAL_VERSION__
#define R_FLOOR(x) floor(x)
#else
#define R_FLOOR(x) std::floor(x)
#endif

// The point of foot hull t closest to the point c (both in the hull's frame): written to q, the unit vector
// from c towards it to n; returns the distance. If c is over a face, that is the face whose plane is farthest
// from c, and the answer is c's projection onto it. Otherwise the closest point is on an edge or a corner
// between the faces whose planes are farthest from c: the projection is clamped into the polygon of each of
// the TF_TRY farthest and the nearest result kept (with one face only, two faces nearly as far would give
// answers a quarter of a millimetre apart depending on which wins).
#define TF_TRY 3
FN real hull_point(int t, TP const real* c, TP real* q, TP real* n) {
  int f0 = tf_faceadr[t], f1 = f0 + tf_nface[t];
  int fi[TF_TRY];
  real fd[TF_TRY];
  for (int j = 0; j < TF_TRY; j++) { fi[j] = f0; fd[j] = K(-1e30); }
  for (int f = f0; f < f1; f++) {
    real d = tf_fn[f * 3] * c[0] + tf_fn[f * 3 + 1] * c[1] + tf_fn[f * 3 + 2] * c[2] - tf_fo[f];
    if (d > fd[TF_TRY - 1]) {  // into the sorted list of the farthest
      int j = TF_TRY - 1;
      while (j > 0 && d > fd[j - 1]) { fd[j] = fd[j - 1]; fi[j] = fi[j - 1]; j--; }
      fd[j] = d; fi[j] = f;
    }
  }
  real best = fd[0];
  real bq0 = K(0), bq1 = K(0), bq2 = K(0), blen2 = K(1e30);
  for (int j = 0; j < TF_TRY; j++) {
    int g = fi[j];
    real fn0 = tf_fn[g * 3], fn1 = tf_fn[g * 3 + 1], fn2 = tf_fn[g * 3 + 2];
    real p0 = c[0] - fd[j] * fn0, p1 = c[1] - fd[j] * fn1, p2 = c[2] - fd[j] * fn2;  // c on the face's plane
    real q0 = p0, q1 = p1, q2 = p2, bd = K(1e30);
    int nv = tf_fnv[g], outside = 0;
    for (int i = 0; i < nv; i++) {
      int ia = tf_fv[g * TF_FV + i] * 3, ib = tf_fv[g * TF_FV + (i + 1 < nv ? i + 1 : 0)] * 3;
      real a0 = tf_vert[ia], a1 = tf_vert[ia + 1], a2 = tf_vert[ia + 2];
      real e0 = tf_vert[ib] - a0, e1 = tf_vert[ib + 1] - a1, e2 = tf_vert[ib + 2] - a2;
      real r0 = p0 - a0, r1 = p1 - a1, r2 = p2 - a2;
      // the polygon is to the left of each edge (seen from outside): (n x e) . r < 0 is outside this edge
      real s = (fn1 * e2 - fn2 * e1) * r0 + (fn2 * e0 - fn0 * e2) * r1 + (fn0 * e1 - fn1 * e0) * r2;
      if (s < K(0)) {
        real tt = (r0 * e0 + r1 * e1 + r2 * e2) / (e0 * e0 + e1 * e1 + e2 * e2);
        tt = R_MIN(R_MAX(tt, K(0)), K(1));
        real x0 = a0 + tt * e0 - p0, x1 = a1 + tt * e1 - p1, x2 = a2 + tt * e2 - p2;
        real d2 = x0 * x0 + x1 * x1 + x2 * x2;
        if (d2 < bd) { bd = d2; q0 = p0 + x0; q1 = p1 + x1; q2 = p2 + x2; }
        outside = 1;
      }
    }
    real v0 = q0 - c[0], v1 = q1 - c[1], v2 = q2 - c[2];
    real len2 = v0 * v0 + v1 * v1 + v2 * v2;
    if (len2 < blen2) { blen2 = len2; bq0 = q0; bq1 = q1; bq2 = q2; }
    if (j == 0 && !outside) break;  // c is over the farthest face: that is the answer
  }
  real len = R_SQRT(blen2);
  if (best > K(0) && len > K(1e-9)) {
    q[0] = bq0; q[1] = bq1; q[2] = bq2;
    n[0] = (bq0 - c[0]) / len; n[1] = (bq1 - c[1]) / len; n[2] = (bq2 - c[2]) / len;
    return len;
  }
  // c is inside the hull: out through the nearest face
  int g = fi[0];
  q[0] = c[0] - best * tf_fn[g * 3]; q[1] = c[1] - best * tf_fn[g * 3 + 1]; q[2] = c[2] - best * tf_fn[g * 3 + 2];
  n[0] = -tf_fn[g * 3]; n[1] = -tf_fn[g * 3 + 1]; n[2] = -tf_fn[g * 3 + 2];
  return best;
}

// Keeps a penetrating contact (distance, hull point, normal) if it is among the NTC deepest so far.
FN void ter_keep(TP real* td, TP real* tq, TP real* tn, real dist, TP const real* q, TP const real* n) {
  if (!(dist < K(0))) return;
  int worst = 0;
  for (int i = 1; i < NTC; i++) if (td[i] > td[worst]) worst = i;
  if (dist < td[worst]) {
    td[worst] = dist;
    for (int k = 0; k < 3; k++) { tq[worst * 3 + k] = q[k]; tn[worst * 3 + k] = n[k]; }
  }
}

// A round shape against foot hull t, in the hull's frame: the sphere of radius r at c0 (capsule 0), or the
// capsule of that radius from c0 to c0 + e.
//
// A capsule (a door strip) can touch a sole along a line, so it gets up to two contacts. How deep a point of
// its axis is in the hull is bounded by its distance to the hull's face planes, each linear along the axis; the
// largest of them is convex and piecewise linear, so its minimum (the deepest point of the axis) is found by
// bisection, and where it stays within a tenth of that depth is an interval in closed form. A short interval
// is a point contact, at the deepest point; a long one is a line contact, with a contact at each end. The
// contacts themselves are then exact (hull_point).
FN void ter_shape(int t, TP const real* c0, TP const real* e, real r, int capsule, TP real* td, TP real* tq, TP real* tn) {
  real sp[2];
  int np = 1;
  sp[0] = K(0); sp[1] = K(0);
  if (capsule) {
    // the part of the axis a foot could reach, around its point nearest the hull's centre
    real oe = K(0), ee = K(0), oo = K(0);
    for (int k = 0; k < 3; k++) { real o = c0[k] - tf_center[t * 3 + k]; oe += o * e[k]; ee += e[k] * e[k]; oo += o * o; }
    ee = R_MAX(ee, K(1e-12));
    real sc = R_MIN(R_MAX(-oe / ee, K(0)), K(1));
    real gap2 = oo + sc * (K(2) * oe + sc * ee);  // squared distance from the hull's centre to that point
    real far = r + TER_REACH;
    if (gap2 >= far * far) return;
    real span = TER_REACH / R_SQRT(ee);
    real lo = R_MAX(sc - span, K(0)), hi = R_MIN(sc + span, K(1));
    int f0 = tf_faceadr[t], nf = tf_nface[t];
    real fa[TF_MAXF], fb[TF_MAXF];
    for (int f = 0; f < nf; f++) {
      int g = (f0 + f) * 3;
      fa[f] = tf_fn[g] * c0[0] + tf_fn[g + 1] * c0[1] + tf_fn[g + 2] * c0[2] - tf_fo[f0 + f];
      fb[f] = tf_fn[g] * e[0] + tf_fn[g + 1] * e[1] + tf_fn[g + 2] * e[2];
    }
    real alo = K(0), blo = K(0), ahi = K(0), bhi = K(0);
    int has_lo = 0, has_hi = 0;
    for (int it = 0; it < 7; it++) {
      real mid = K(0.5) * (lo + hi), best = K(-1e30), ba = K(0), bb = K(0);
      for (int f = 0; f < nf; f++) {
        real d = fa[f] + fb[f] * mid;
        if (d > best) { best = d; ba = fa[f]; bb = fb[f]; }
      }
      if (bb > K(0)) { hi = mid; ahi = ba; bhi = bb; has_hi = 1; }
      else { lo = mid; alo = ba; blo = bb; has_lo = 1; }
    }
    real sm = K(0.5) * (lo + hi);
    if (has_lo && has_hi && blo < bhi) sm = R_MIN(R_MAX((alo - ahi) / (bhi - blo), lo), hi);  // where the two planes cross
    else if (!has_lo) sm = lo;
    else if (!has_hi) sm = hi;
    real dmin = K(-1e30);
    for (int f = 0; f < nf; f++) dmin = R_MAX(dmin, fa[f] + fb[f] * sm);
    if (dmin >= r) return;  // the axis is nowhere within r of the hull
    real level = dmin + K(0.1) * (r - dmin);
    real sa = K(0), sb = K(1);
    for (int f = 0; f < nf; f++) {
      if (fb[f] > K(1e-9)) sb = R_MIN(sb, (level - fa[f]) / fb[f]);
      else if (fb[f] < K(-1e-9)) sa = R_MAX(sa, (level - fa[f]) / fb[f]);
    }
    if ((sb - sa) * (sb - sa) * ee > TER_LINE * TER_LINE) { sp[0] = sa; sp[1] = sb; np = 2; }
    else sp[0] = sm;
  }
  for (int i = 0; i < np; i++) {
    real c[3], q[3], n[3];
    real gap2 = K(0);  // nothing within r of the hull's bounding box: no contact
    for (int k = 0; k < 3; k++) {
      c[k] = c0[k] + sp[i] * e[k];
      real g = R_MAX(R_ABS(c[k] - tf_center[t * 3 + k]) - tf_half[t * 3 + k], K(0));
      gap2 += g * g;
    }
    if (gap2 >= r * r) continue;
    real dist = hull_point(t, c, q, n) - r;
    if (capsule) {
      // from the hull point back to the axis: the capsule's surface is nearest along a perpendicular to its axis
      real s2 = K(0), ee = K(0);
      for (int k = 0; k < 3; k++) { s2 += (q[k] - c0[k]) * e[k]; ee += e[k] * e[k]; }
      s2 = R_MIN(R_MAX(s2 / R_MAX(ee, K(1e-12)), K(0)), K(1));
      real v[3], len = K(0);
      for (int k = 0; k < 3; k++) { v[k] = q[k] - (c0[k] + s2 * e[k]); len += v[k] * v[k]; }
      len = R_SQRT(len);
      if (dist > -r && len > K(1e-9)) {  // (not for an axis point inside the hull)
        dist = len - r;
        for (int k = 0; k < 3; k++) n[k] = v[k] / len;
      }
    }
    ter_keep(td, tq, tn, dist, q, n);
  }
}

// The terrain contact points of foot-floor pair p, whose hull is at gpos with orientation gmat (row-major).
FN void collide_terrain(TP Work& w, int p, TP const real* gpos, TP const real* gmat, PARP ter, PARP tenv) {
  int t = pair_tmesh[p];
  real floor_z = pair_plane_pos[p * 3 + 2];
  // the cell of the (repeating) tile this foot is in lists the shapes it could touch
  int ix = (int)R_FLOOR((gpos[0] + TER_HALF) * TER_ICELL), iy = (int)R_FLOOR((gpos[1] + TER_HALF) * TER_ICELL);
  ix -= TER_G * (int)R_FLOOR((real)ix / K(TER_G)); iy -= TER_G * (int)R_FLOOR((real)iy / K(TER_G));
  int cell = (iy * TER_G + ix) * TER_S;
#if TER_RUG
  int bare = ter[cell] < K(0) && !(tenv[TER_NSHAPE] > K(0));
#else
  int bare = ter[cell] < K(0);
#endif
  if (bare) {  // nothing here: most feet, most of the time
    for (int i = 0; i < NTC; i++) w.con_dist[p * NPC + 4 + i] = K(1);
    return;
  }
  real td[NTC], tq[NTC * 3], tn[NTC * 3];
  for (int i = 0; i < NTC; i++) td[i] = K(1);
  for (int k = 0; k < TER_S; k++) {
    int id = (int)ter[cell + k];
    if (id < 0) break;
    real h = tenv[id];
    if (!(h > K(0))) continue;  // not in this environment
    int sa = TER_SHAPES + id * TER_SW;
    real r = ter[sa + 4];
    real dx = ter[sa] - gpos[0], dy = ter[sa + 1] - gpos[1];
    dx -= TER_TILE * R_FLOOR(dx / TER_TILE + K(0.5)); dy -= TER_TILE * R_FLOOR(dy / TER_TILE + K(0.5));  // its nearest image
    real dz = floor_z + h - r - gpos[2];
    real ex = ter[sa + 2], ey = ter[sa + 3];
    real c0[3], e[3];
    for (int a = 0; a < 3; a++) {  // into the hull's frame
      c0[a] = gmat[a] * dx + gmat[3 + a] * dy + gmat[6 + a] * dz;
      e[a] = gmat[a] * ex + gmat[3 + a] * ey;
    }
    ter_shape(t, c0, e, r, ter[sa + 5] > K(0.5), td, tq, tn);
  }
#if TER_RUG
  // The rug's lips: each edge of a strip is a capsule lying along it, its top level with the rug (the raised
  // floor itself is in collide's plane points). Its radius is RUG_LIP of the rug's thickness, or more for a
  // thick rug, so that no more than RUG_FACE of bare vertical face is left under it.
  real rug_h = tenv[TER_NSHAPE];
  if (rug_h > K(0)) {
    real u = RUG_NX * gpos[0] + RUG_NY * gpos[1] - RUG_OFF;
    real base = RUG_PERIOD * R_FLOOR(u / RUG_PERIOD);
    real rho = R_MAX(RUG_LIP * rug_h, rug_h - RUG_FACE);
    real dz = floor_z + rug_h - rho - gpos[2];
    for (int j = 0; j < 3; j++) {  // the edges of this strip and the next one's first
      real du = base + (j == 0 ? K(0) : (j == 1 ? RUG_W : RUG_PERIOD)) - u;
      if (R_ABS(du) > TER_REACH + rho) continue;
      // from the edge's point nearest the foot, RUG_SPAN each way along the edge (-ny, nx)
      real dx = RUG_NX * du + RUG_NY * RUG_SPAN, dy = RUG_NY * du - RUG_NX * RUG_SPAN;
      real ex = -RUG_NY * K(2) * RUG_SPAN, ey = RUG_NX * K(2) * RUG_SPAN;
      real c0[3], e[3];
      for (int a = 0; a < 3; a++) {
        c0[a] = gmat[a] * dx + gmat[3 + a] * dy + gmat[6 + a] * dz;
        e[a] = gmat[a] * ex + gmat[3 + a] * ey;
      }
      ter_shape(t, c0, e, rho, 1, td, tq, tn);
    }
  }
#endif
  for (int i = 0; i < NTC; i++) {
    int c = p * NPC + 4 + i;
    real dist = td[i];
    w.con_dist[c] = dist;
    if (!(dist < K(0))) continue;
    real a3[3], b3[3], c3[3];
    for (int a = 0; a < 3; a++) {
      a3[a] = gmat[a * 3] * tn[i * 3] + gmat[a * 3 + 1] * tn[i * 3 + 1] + gmat[a * 3 + 2] * tn[i * 3 + 2];
      real qw = gpos[a] + gmat[a * 3] * tq[i * 3] + gmat[a * 3 + 1] * tq[i * 3 + 1] + gmat[a * 3 + 2] * tq[i * 3 + 2];
      w.con_pos[c * 3 + a] = qw - K(0.5) * dist * a3[a];  // midway between the two surfaces, as for the plane
    }
    // contact frame from the normal (MJX math.make_frame)
    normalize_n(a3, 3);
    if (a3[1] > K(-0.5) && a3[1] < K(0.5)) { b3[0] = K(0); b3[1] = K(1); b3[2] = K(0); }
    else { b3[0] = K(0); b3[1] = K(0); b3[2] = K(1); }
    real ab = a3[0] * b3[0] + a3[1] * b3[1] + a3[2] * b3[2];
    for (int a = 0; a < 3; a++) b3[a] -= a3[a] * ab;
    normalize_n(b3, 3);
    cross3(c3, a3, b3);
    int fa = (p * NTC + i) * 9;
    for (int a = 0; a < 3; a++) { w.ter_frame[fa + a] = a3[a]; w.ter_frame[fa + 3 + a] = b3[a]; w.ter_frame[fa + 6 + a] = c3[a]; }
  }
}
#endif

// ------------------------------------------------------------ collision

// MJX plane_convex: up to four hull vertices per foot, chosen to span the patch.
// ter, tenv: what lies on the floor (shared) and this environment's row of it; read only when NTC > 0.
FN void collide(TP Work& w, PARP ter, PARP tenv) {
  for (int p = 0; p < NPAIR; p++) {
    int b = pair_body[p];
    real gpos[3], gquat[4], gmat[9], t3[3], t4[4];
    for (int k = 0; k < 3; k++) t3[k] = pair_gpos[p * 3 + k];
    quat_rot(gpos, w.xquat + b * 4, t3);
    for (int k = 0; k < 3; k++) gpos[k] += w.xpos[b * 3 + k];
    for (int k = 0; k < 4; k++) t4[k] = pair_gquat[p * 4 + k];
    quat_mul(gquat, w.xquat + b * 4, t4);
    quat_to_mat(gmat, gquat);
    real nw[3], ppos[3], n[3], rel[3];
    for (int k = 0; k < 3; k++) { nw[k] = pair_plane_n[p * 3 + k]; rel[k] = pair_plane_pos[p * 3 + k] - gpos[k]; }
    for (int k = 0; k < 3; k++) {  // into the mesh frame: mat^T @ v
      ppos[k] = gmat[k] * rel[0] + gmat[3 + k] * rel[1] + gmat[6 + k] * rel[2];
      n[k] = gmat[k] * nw[0] + gmat[3 + k] * nw[1] + gmat[6 + k] * nw[2];
    }
    int nvert = pair_nvert[p];
    int va = pair_vertadr[p];
    real support[MAXVERT];
    real smax = K(-1e30);
#if TER_RUG
    // A rug (terrain.py Rug) is raised floor: a vertex over a strip is that much deeper in. Feet clear of every
    // edge are wholly on or off (rug_mode 1 or 0); for a foot near an edge each vertex is placed (2).
    real rug_h = tenv[TER_NSHAPE], rug_u = K(0), rug_g0 = K(0), rug_g1 = K(0), rug_g2 = K(0);
    int rug_mode = 0;
    if (rug_h > K(0)) {
      rug_u = RUG_NX * gpos[0] + RUG_NY * gpos[1] - RUG_OFF;
      real ph = rug_u - RUG_PERIOD * R_FLOOR(rug_u / RUG_PERIOD);
      real edge = R_MIN(R_MIN(ph, R_ABS(ph - RUG_W)), RUG_PERIOD - ph);
      if (edge > TER_REACH) rug_mode = ph < RUG_W ? 1 : 0;
      else {
        rug_mode = 2;
        rug_g0 = RUG_NX * gmat[0] + RUG_NY * gmat[3]; rug_g1 = RUG_NX * gmat[1] + RUG_NY * gmat[4]; rug_g2 = RUG_NX * gmat[2] + RUG_NY * gmat[5];
      }
    }
#endif
    for (int v = 0; v < nvert; v++) {
      real s = (ppos[0] - mesh_vert[(va + v) * 3]) * n[0] + (ppos[1] - mesh_vert[(va + v) * 3 + 1]) * n[1] +
               (ppos[2] - mesh_vert[(va + v) * 3 + 2]) * n[2];
      support[v] = s;
      smax = R_MAX(smax, s);
    }
#if TER_RUG
    if (rug_mode) {  // (a pass of its own: a foot is seldom on a rug, and a test per vertex in the loop above costs every foot)
      smax = K(-1e30);
      for (int v = 0; v < nvert; v++) {
        int on = rug_mode == 1;
        if (!on) {
          real u = rug_u + rug_g0 * mesh_vert[(va + v) * 3] + rug_g1 * mesh_vert[(va + v) * 3 + 1] + rug_g2 * mesh_vert[(va + v) * 3 + 2];
          on = u - RUG_PERIOD * R_FLOOR(u / RUG_PERIOD) < RUG_W;
        }
        if (on) support[v] += rug_h;
        smax = R_MAX(smax, support[v]);
      }
    }
#endif
    // MJX keeps only vertices within 1 mm of the deepest one (con_patch = 1e-3). On a soft floor a foot sinks
    // in further than that and tilts, and its contact shrinks to one edge; a larger con_patch keeps every
    // penetrating vertex in the running, as native MuJoCo does (model.py export, patch).
    real thresh = R_MAX(K(0), smax - con_patch);
    // _manifold_points (argmax takes the first maximum, as in numpy/jax)
    int idx[4];
    real best;
    real a[3], bb[3], c[3], ab[3], ac[3], bc[3], d3[3];
    idx[0] = 0; best = K(-1e30);
    for (int v = 0; v < nvert; v++) {
      real dm = support[v] > thresh ? K(0) : K(-1e6);
      if (dm > best) { best = dm; idx[0] = v; }
    }
    for (int k = 0; k < 3; k++) a[k] = mesh_vert[(va + idx[0]) * 3 + k];
    idx[1] = 0; best = K(-1e30);
    for (int v = 0; v < nvert; v++) {
      real dm = support[v] > thresh ? K(0) : K(-1e6);
      real e = K(0);
      for (int k = 0; k < 3; k++) { real q = a[k] - mesh_vert[(va + v) * 3 + k]; e += q * q; }
      e += dm;
      if (e > best) { best = e; idx[1] = v; }
    }
    for (int k = 0; k < 3; k++) { bb[k] = mesh_vert[(va + idx[1]) * 3 + k]; d3[k] = a[k] - bb[k]; }
    cross3(ab, n, d3);
    idx[2] = 0; best = K(-1e30);
    for (int v = 0; v < nvert; v++) {
      real dm = support[v] > thresh ? K(0) : K(-1e6);
      real e = K(0);
      for (int k = 0; k < 3; k++) e += (a[k] - mesh_vert[(va + v) * 3 + k]) * ab[k];
      e = R_ABS(e) + dm;
      if (e > best) { best = e; idx[2] = v; }
    }
    for (int k = 0; k < 3; k++) { c[k] = mesh_vert[(va + idx[2]) * 3 + k]; d3[k] = a[k] - c[k]; }
    cross3(ac, n, d3);
    for (int k = 0; k < 3; k++) d3[k] = bb[k] - c[k];
    cross3(bc, n, d3);
    idx[3] = 0; best = K(-1e30);
    for (int v = 0; v < nvert; v++) {
      real dm = support[v] > thresh ? K(0) : K(-1e6);
      real e1 = K(0), e2 = K(0);
      for (int k = 0; k < 3; k++) {
        e1 += (bb[k] - mesh_vert[(va + v) * 3 + k]) * bc[k];
        e2 += (a[k] - mesh_vert[(va + v) * 3 + k]) * ac[k];
      }
      real e = (R_ABS(e1) + dm) + (R_ABS(e2) + dm);
      if (e > best) { best = e; idx[3] = v; }
    }
    for (int i = 0; i < 4; i++) {
      int unique = 1;
      for (int j = 0; j < i; j++) if (idx[j] == idx[i]) unique = 0;
      real dist = unique ? -support[idx[i]] : K(1);
      int ci = p * NPC + i;
      w.con_dist[ci] = dist;
      for (int k = 0; k < 3; k++) {
        real vw = gpos[k] + gmat[k * 3] * mesh_vert[(va + idx[i]) * 3] + gmat[k * 3 + 1] * mesh_vert[(va + idx[i]) * 3 + 1] +
                  gmat[k * 3 + 2] * mesh_vert[(va + idx[i]) * 3 + 2];
        w.con_pos[ci * 3 + k] = vw - K(0.5) * dist * nw[k];
      }
    }
#if NTC > 0
    collide_terrain(w, p, gpos, gmat, ter, tenv);
#endif
  }
}

// ------------------------------------------- mesh-vs-mesh collision
//
// MJX's convex_convex: a separating-axis test over the face normals of both
// hulls and over edge pairs (pruned with the Gauss-map arc test), then either
// one edge-edge contact or a clipped face-face manifold of up to four points.
// It runs only when the two hulls' oriented bounding boxes overlap, which
// for the duck's feet is almost never; when they do not, the hulls cannot
// touch and MJX reports no penetration either. The test has to be tight: a
// GPU dispatch waits for its slowest threads, so a loose one (bounding
// spheres) that sent a few stumbling robots down this path cost every step.

#if NMM > 0
#define MM_NEG_INF K(-1e30)
#define MM_NPTS (4 * CM_FV)

// MJX _manifold_points: four well-spread points among the masked ones.
FN void mm_manifold_points(TP const real* poly, TP const int* mask, int n, TP const real* nrm, TP int* idx) {
  real best;
  real a[3], bb[3], c[3], ab[3], ac[3], bc[3], d3[3];
  idx[0] = 0; best = MM_NEG_INF;
  for (int v = 0; v < n; v++) { real dm = mask[v] ? K(0) : K(-1e6); if (dm > best) { best = dm; idx[0] = v; } }
  for (int k = 0; k < 3; k++) a[k] = poly[idx[0] * 3 + k];
  idx[1] = 0; best = MM_NEG_INF;
  for (int v = 0; v < n; v++) {
    real e = K(0);
    for (int k = 0; k < 3; k++) { real q = a[k] - poly[v * 3 + k]; e += q * q; }
    e += mask[v] ? K(0) : K(-1e6);
    if (e > best) { best = e; idx[1] = v; }
  }
  for (int k = 0; k < 3; k++) { bb[k] = poly[idx[1] * 3 + k]; d3[k] = a[k] - bb[k]; }
  cross3(ab, nrm, d3);
  idx[2] = 0; best = MM_NEG_INF;
  for (int v = 0; v < n; v++) {
    real e = K(0);
    for (int k = 0; k < 3; k++) e += (a[k] - poly[v * 3 + k]) * ab[k];
    e = R_ABS(e) + (mask[v] ? K(0) : K(-1e6));
    if (e > best) { best = e; idx[2] = v; }
  }
  for (int k = 0; k < 3; k++) { c[k] = poly[idx[2] * 3 + k]; d3[k] = a[k] - c[k]; }
  cross3(ac, nrm, d3);
  for (int k = 0; k < 3; k++) d3[k] = bb[k] - c[k];
  cross3(bc, nrm, d3);
  idx[3] = 0; best = MM_NEG_INF;
  for (int v = 0; v < n; v++) {
    real dm = mask[v] ? K(0) : K(-1e6);
    real e1 = K(0), e2 = K(0);
    for (int k = 0; k < 3; k++) {
      e1 += (bb[k] - poly[v * 3 + k]) * bc[k];
      e2 += (a[k] - poly[v * 3 + k]) * ac[k];
    }
    real e = (R_ABS(e1) + dm) + (R_ABS(e2) + dm);
    if (e > best) { best = e; idx[3] = v; }
  }
}

// MJX _clip_edge_to_planes: clip segment p0-p1 against `np` planes; returns the mask.
FN int mm_clip_edge(TP const real* p0, TP const real* p1, TP const real* ppts, TP const real* pn, int np,
                    TP real* o0, TP real* o1) {
  real cand[CM_FV * 3];
  int f0[CM_FV], f1[CM_FV];
  int both = 0;
  real ab[3];
  for (int k = 0; k < 3; k++) ab[k] = p1[k] - p0[k];
  for (int i = 0; i < np; i++) {
    TP const real* q = ppts + i * 3;
    TP const real* n = pn + i * 3;
    f0[i] = ((p0[0] - q[0]) * n[0] + (p0[1] - q[1]) * n[1] + (p0[2] - q[2]) * n[2]) > K(1e-6);
    f1[i] = ((p1[0] - q[0]) * n[0] + (p1[1] - q[1]) * n[1] + (p1[2] - q[2]) * n[2]) > K(1e-6);
    both = both || (f0[i] && f1[i]);
    // closest point of the segment to the plane
    real d = q[0] * n[0] + q[1] * n[1] + q[2] * n[2];
    real denom = n[0] * ab[0] + n[1] * ab[1] + n[2] * ab[2];
    real t = (d - (n[0] * p0[0] + n[1] * p0[1] + n[2] * p0[2])) / (denom + (denom == K(0) ? K(1e-6) : K(0)));
    t = R_MIN(R_MAX(t, K(0)), K(1));
    for (int k = 0; k < 3; k++) cand[i * 3 + k] = p0[k] + t * ab[k];
  }
  // new p0: among (clipped point if p0 is in front of that plane, else p0), the one furthest along p0 -> p1
  real n0[3], n1[3];
  real best = MM_NEG_INF;
  for (int i = 0; i < np; i++) {
    real e[3];
    for (int k = 0; k < 3; k++) e[k] = f0[i] ? cand[i * 3 + k] : p0[k];
    real dd = (e[0] - p0[0]) * ab[0] + (e[1] - p0[1]) * ab[1] + (e[2] - p0[2]) * ab[2];
    if (dd > best) { best = dd; for (int k = 0; k < 3; k++) n0[k] = e[k]; }
  }
  best = MM_NEG_INF;
  for (int i = 0; i < np; i++) {
    real e[3];
    for (int k = 0; k < 3; k++) e[k] = f1[i] ? cand[i * 3 + k] : p1[k];
    real dd = -((e[0] - p1[0]) * ab[0] + (e[1] - p1[1]) * ab[1] + (e[2] - p1[2]) * ab[2]);
    if (dd > best) { best = dd; for (int k = 0; k < 3; k++) n1[k] = e[k]; }
  }
  int mask = !both;
  for (int k = 0; k < 3; k++) { o0[k] = mask ? n0[k] : p0[k]; o1[k] = mask ? n1[k] : p1[k]; }
  real flip = (p0[0] - p1[0]) * (o0[0] - o1[0]) + (p0[1] - p1[1]) * (o0[1] - o1[1]) + (p0[2] - p1[2]) * (o0[2] - o1[2]);
  if (flip < K(0)) mask = 0;
  return mask;
}

// MJX _create_contact_manifold: clip the incident face against the reference face.
FN void mm_face_manifold(TP const real* ref, TP const real* inc, TP const real* refn, TP const real* incn,
                         TP real* dist, TP real* pos) {
  real cp0[CM_FV * 3], cpn[CM_FV * 3], sp0[CM_FV * 3], spn[CM_FV * 3];
  real pts[MM_NPTS * 3], proj[MM_NPTS * 3];
  int mask[MM_NPTS];
  real e[3];
  for (int i = 0; i < CM_FV; i++) {
    int pi = (i + CM_FV - 1) % CM_FV;
    for (int k = 0; k < 3; k++) { cp0[i * 3 + k] = ref[pi * 3 + k]; e[k] = ref[i * 3 + k] - ref[pi * 3 + k]; }
    cross3(cpn + i * 3, e, refn);
    for (int k = 0; k < 3; k++) { sp0[i * 3 + k] = inc[pi * 3 + k]; e[k] = inc[i * 3 + k] - inc[pi * 3 + k]; }
    cross3(spn + i * 3, e, incn);
  }
  // incident edges against the reference face's side planes
  for (int i = 0; i < CM_FV; i++) {
    int m = mm_clip_edge(sp0 + i * 3, inc + i * 3, cp0, cpn, CM_FV, pts + (2 * i) * 3, pts + (2 * i + 1) * 3);
    mask[2 * i] = m; mask[2 * i + 1] = m;
  }
  // reference edges, projected onto the incident face's plane, against its side planes
  real d = inc[0] * incn[0] + inc[1] * incn[1] + inc[2] * incn[2];
  real denom = refn[0] * incn[0] + refn[1] * incn[1] + refn[2] * incn[2];
  real den = denom + (denom == K(0) ? K(1e-6) : K(0));
  for (int i = 0; i < CM_FV; i++) {
    real a0[3], a1[3];
    TP const real* c0 = cp0 + i * 3;
    TP const real* c1 = ref + i * 3;
    real t0 = (d - (c0[0] * incn[0] + c0[1] * incn[1] + c0[2] * incn[2])) / den;
    real t1 = (d - (c1[0] * incn[0] + c1[1] * incn[1] + c1[2] * incn[2])) / den;
    for (int k = 0; k < 3; k++) { a0[k] = c0[k] + t0 * refn[k]; a1[k] = c1[k] + t1 * refn[k]; }
    int j = 2 * CM_FV + 2 * i;
    int m = mm_clip_edge(a0, a1, sp0, spn, CM_FV, pts + j * 3, pts + (j + 1) * 3);
    mask[j] = m; mask[j + 1] = m;
  }
  // project onto the reference plane; keep points behind it
  real nh[3];
  for (int k = 0; k < 3; k++) nh[k] = refn[k];
  normalize_n(nh, 3);
  for (int j = 0; j < MM_NPTS; j++) {
    real dd = (pts[j * 3] - ref[0]) * nh[0] + (pts[j * 3 + 1] - ref[1]) * nh[1] + (pts[j * 3 + 2] - ref[2]) * nh[2];
    for (int k = 0; k < 3; k++) proj[j * 3 + k] = pts[j * 3 + k] - dd * nh[k];
    real behind = -((pts[j * 3] - ref[0]) * refn[0] + (pts[j * 3 + 1] - ref[1]) * refn[1] + (pts[j * 3 + 2] - ref[2]) * refn[2]);
    mask[j] = mask[j] && (behind > K(1e-6));
  }
  int idx[4];
  mm_manifold_points(proj, mask, MM_NPTS, refn, idx);
  for (int i = 0; i < 4; i++) {
    int j = idx[i];
    real pen = -((pts[j * 3] - proj[j * 3]) * refn[0] + (pts[j * 3 + 1] - proj[j * 3 + 1]) * refn[1] +
                 (pts[j * 3 + 2] - proj[j * 3 + 2]) * refn[2]);
    dist[i] = mask[j] ? -pen : K(1);
    for (int k = 0; k < 3; k++) pos[i * 3 + k] = proj[j * 3 + k];
  }
}

FN void mm_closest_on_segment(TP const real* a, TP const real* b, TP const real* pt, TP real* out, TP real* d2) {
  real ab[3], t = K(0), den = K(1e-6);
  for (int k = 0; k < 3; k++) { ab[k] = b[k] - a[k]; t += (pt[k] - a[k]) * ab[k]; den += ab[k] * ab[k]; }
  t = R_MIN(R_MAX(t / den, K(0)), K(1));
  real s = K(0);
  for (int k = 0; k < 3; k++) { out[k] = a[k] + t * ab[k]; s += (pt[k] - out[k]) * (pt[k] - out[k]); }
  *d2 = s;
}

// MJX math.closest_segment_to_segment_points
FN void mm_segment_segment(TP const real* a0, TP const real* a1, TP const real* b0, TP const real* b1,
                           TP real* ba, TP real* bbp) {
  real da[3], db[3], am[3], bm[3];
  for (int k = 0; k < 3; k++) { da[k] = a1[k] - a0[k]; db[k] = b1[k] - b0[k]; }
  real la = normalize_n(da, 3), lb = normalize_n(db, 3);
  real ha = K(0.5) * la, hb = K(0.5) * lb;
  real dd = K(0), dat = K(0), dbt = K(0);
  for (int k = 0; k < 3; k++) {
    am[k] = a0[k] + da[k] * ha; bm[k] = b0[k] + db[k] * hb;
    dd += da[k] * db[k];
  }
  for (int k = 0; k < 3; k++) { dat += da[k] * (am[k] - bm[k]); dbt += db[k] * (am[k] - bm[k]); }
  real denom = K(1) - dd * dd;
  real ta = (-dat + dd * dbt) / (denom + K(1e-6));
  real tb = dbt + ta * dd;
  ta = R_MIN(R_MAX(ta, -ha), ha);
  tb = R_MIN(R_MAX(tb, -hb), hb);
  real na[3], nb[3], d1, d2;
  for (int k = 0; k < 3; k++) { ba[k] = am[k] + da[k] * ta; bbp[k] = bm[k] + db[k] * tb; }
  mm_closest_on_segment(a0, a1, bbp, na, &d1);
  mm_closest_on_segment(b0, b1, ba, nb, &d2);
  if (d1 < d2) { for (int k = 0; k < 3; k++) ba[k] = na[k]; }
  else { for (int k = 0; k < 3; k++) bbp[k] = nb[k]; }
}

// Collide hull `ma` at (posa, mata) with hull `mb` at (posb, matb); matrices are row-major.
// Results are in world coordinates; the normal is the same for the four points.
FN void convex_convex(int ma, int mb, TP const real* posa, TP const real* mata, TP const real* posb,
                      TP const real* matb, TP real* dist, TP real* pos, TP real* nrm) {
  int nva = cm_nvert[ma], nvb = cm_nvert[mb];
  int nfa = cm_nface[ma], nfb = cm_nface[mb];
  int nea = cm_nedge[ma], neb = cm_nedge[mb];
  int va0 = cm_vertadr[ma], vb0 = cm_vertadr[mb];
  int fa0 = cm_faceadr[ma], fb0 = cm_faceadr[mb];
  int ea0 = cm_edgeadr[ma], eb0 = cm_edgeadr[mb];
  // everything in hull b's frame
  real tp[3], R[9], rel[3];
  for (int k = 0; k < 3; k++) rel[k] = posa[k] - posb[k];
  for (int i = 0; i < 3; i++) {
    tp[i] = matb[i] * rel[0] + matb[3 + i] * rel[1] + matb[6 + i] * rel[2];
    for (int j = 0; j < 3; j++) R[i * 3 + j] = matb[i] * mata[j] + matb[3 + i] * mata[3 + j] + matb[6 + i] * mata[6 + j];
  }
  // Loops run to the compile-time maxima and skip the unused tail: Metal has
  // lost array writes made in loops whose bound is a run-time value.
  real verta[CM_MAXV * 3], norma[CM_MAXF * 3];
  for (int v = 0; v < CM_MAXV; v++)
    for (int i = 0; i < 3; i++)
      verta[v * 3 + i] = v < nva ? tp[i] + R[i * 3] * cm_vert[(va0 + v) * 3] + R[i * 3 + 1] * cm_vert[(va0 + v) * 3 + 1] + R[i * 3 + 2] * cm_vert[(va0 + v) * 3 + 2] : K(0);
  for (int f = 0; f < CM_MAXF; f++)
    for (int i = 0; i < 3; i++)
      norma[f * 3 + i] = f < nfa ? R[i * 3] * cm_fnorm[(fa0 + f) * 3] + R[i * 3 + 1] * cm_fnorm[(fa0 + f) * 3 + 1] + R[i * 3 + 2] * cm_fnorm[(fa0 + f) * 3 + 2] : K(0);

  // face axes: normals of a, then negated normals of b
  int separating = 0, best_idx = 0;
  real best_support = K(1e30);
  real best_axis[3];
  best_axis[0] = K(0); best_axis[1] = K(0); best_axis[2] = K(1);
  for (int ax = 0; ax < 2 * CM_MAXF; ax++) {
    int from_a = ax < CM_MAXF;
    int f = from_a ? ax : ax - CM_MAXF;
    if (f >= (from_a ? nfa : nfb)) continue;
    real axis[3];
    for (int k = 0; k < 3; k++) axis[k] = from_a ? norma[f * 3 + k] : -cm_fnorm[(fb0 + f) * 3 + k];
    real smax = K(-1e30), smin = K(1e30);
    for (int v = 0; v < CM_MAXV; v++)
      if (v < nva) smax = R_MAX(smax, axis[0] * verta[v * 3] + axis[1] * verta[v * 3 + 1] + axis[2] * verta[v * 3 + 2]);
    for (int v = 0; v < CM_MAXV; v++)
      if (v < nvb) smin = R_MIN(smin, axis[0] * cm_vert[(vb0 + v) * 3] + axis[1] * cm_vert[(vb0 + v) * 3 + 1] + axis[2] * cm_vert[(vb0 + v) * 3 + 2]);
    real d = smax - smin;
    if (d < K(0)) { separating = 1; d = K(1e6); }
    if (d < best_support) { best_support = d; best_idx = from_a ? f : nfa + f; for (int k = 0; k < 3; k++) best_axis[k] = axis[k]; }
  }
  int fa = 0, fb = 0;
  real ba = K(-1e30), bbv = K(-1e30);
  for (int f = 0; f < CM_MAXF; f++) {
    if (f >= nfa) continue;
    real d = norma[f * 3] * best_axis[0] + norma[f * 3 + 1] * best_axis[1] + norma[f * 3 + 2] * best_axis[2];
    if (d > ba) { ba = d; fa = f; }
  }
  for (int f = 0; f < CM_MAXF; f++) {
    if (f >= nfb) continue;
    real d = -(cm_fnorm[(fb0 + f) * 3] * best_axis[0] + cm_fnorm[(fb0 + f) * 3 + 1] * best_axis[1] + cm_fnorm[(fb0 + f) * 3 + 2] * best_axis[2]);
    if (d > bbv) { bbv = d; fb = f; }
  }
  real facea[CM_FV * 3], faceb[CM_FV * 3], na[3], nb[3];
  for (int i = 0; i < CM_FV; i++) {
    int ia = cm_face[(fa0 + fa) * CM_FV + i], ib = cm_face[(fb0 + fb) * CM_FV + i];
    for (int k = 0; k < 3; k++) { facea[i * 3 + k] = verta[ia * 3 + k]; faceb[i * 3 + k] = cm_vert[(vb0 + ib) * 3 + k]; }
  }
  for (int k = 0; k < 3; k++) { na[k] = norma[fa * 3 + k]; nb[k] = cm_fnorm[(fb0 + fb) * 3 + k]; }
  // reference face: the one whose normal gave the best axis; the other is the incident face
  real ldist[4], lpos[12], lnrm[3];
  real refp[CM_FV * 3], incp[CM_FV * 3], refn[3], incn[3];
  int a_is_ref = best_idx < nfa;
  for (int i = 0; i < CM_FV * 3; i++) { refp[i] = a_is_ref ? facea[i] : faceb[i]; incp[i] = a_is_ref ? faceb[i] : facea[i]; }
  for (int k = 0; k < 3; k++) { refn[k] = a_is_ref ? na[k] : nb[k]; incn[k] = a_is_ref ? nb[k] : na[k]; }
  mm_face_manifold(refp, incp, refn, incn, ldist, lpos);
  for (int k = 0; k < 3; k++) lnrm[k] = best_axis[k];
  if (separating) for (int i = 0; i < 4; i++) ldist[i] = K(1);

  // edge pairs
  real best_edge = MM_NEG_INF;
  real best_eaxis[3], bea0[3], bea1[3], beb0[3], beb1[3];
  int have_edge = 0;
  for (int eb = 0; eb < CM_MAXE; eb++) {
    if (eb >= neb) continue;
    real b0[3], b1[3], bdir[3], nb1[3], nb2[3];
    for (int k = 0; k < 3; k++) {
      b0[k] = cm_vert[(vb0 + cm_edge[(eb0 + eb) * 2]) * 3 + k];
      b1[k] = cm_vert[(vb0 + cm_edge[(eb0 + eb) * 2 + 1]) * 3 + k];
      bdir[k] = b0[k] - b1[k];
      nb1[k] = -cm_efn[(eb0 + eb) * 6 + k];
      nb2[k] = -cm_efn[(eb0 + eb) * 6 + 3 + k];
    }
    normalize_n(bdir, 3);
    real dc[3];
    cross3(dc, nb2, nb1);
    for (int ea = 0; ea < CM_MAXE; ea++) {
      if (ea >= nea) continue;
      real a0[3], a1[3], adir[3], na1[3], na2[3];
      int i0 = cm_edge[(ea0 + ea) * 2], i1 = cm_edge[(ea0 + ea) * 2 + 1];
      for (int k = 0; k < 3; k++) { a0[k] = verta[i0 * 3 + k]; a1[k] = verta[i1 * 3 + k]; adir[k] = a0[k] - a1[k]; }
      for (int i = 0; i < 3; i++) {
        na1[i] = R[i * 3] * cm_efn[(ea0 + ea) * 6] + R[i * 3 + 1] * cm_efn[(ea0 + ea) * 6 + 1] + R[i * 3 + 2] * cm_efn[(ea0 + ea) * 6 + 2];
        na2[i] = R[i * 3] * cm_efn[(ea0 + ea) * 6 + 3] + R[i * 3 + 1] * cm_efn[(ea0 + ea) * 6 + 4] + R[i * 3 + 2] * cm_efn[(ea0 + ea) * 6 + 5];
      }
      normalize_n(adir, 3);
      real axis[3];
      cross3(axis, adir, bdir);
      int degenerate = (axis[0] * axis[0] + axis[1] * axis[1] + axis[2] * axis[2]) < K(1e-6);
      normalize_n(axis, 3);
      real sgn = ((axis[0] * (a0[0] - tp[0]) + axis[1] * (a0[1] - tp[1]) + axis[2] * (a0[2] - tp[2])) > K(0)) ? K(1) : K(-1);
      for (int k = 0; k < 3; k++) axis[k] *= sgn;
      real ed = axis[0] * (b0[0] - a0[0]) + axis[1] * (b0[1] - a0[1]) + axis[2] * (b0[2] - a0[2]);
      // Gauss-map test: do the arcs (na1, na2) and (-nb1, -nb2) intersect?
      real bax[3];
      cross3(bax, na2, na1);
      real cba = nb1[0] * bax[0] + nb1[1] * bax[1] + nb1[2] * bax[2];
      real dba = nb2[0] * bax[0] + nb2[1] * bax[1] + nb2[2] * bax[2];
      real adc = na1[0] * dc[0] + na1[1] * dc[1] + na1[2] * dc[2];
      real bdc = na2[0] * dc[0] + na2[1] * dc[1] + na2[2] * dc[2];
      int mink = (cba * dba < K(0)) && (adc * bdc < K(0)) && (cba * bdc > K(0));
      if (degenerate || !mink) ed = MM_NEG_INF;
      if (!have_edge || ed > best_edge) {
        have_edge = 1;
        best_edge = ed;
        for (int k = 0; k < 3; k++) { best_eaxis[k] = axis[k]; bea0[k] = a0[k]; bea1[k] = a1[k]; beb0[k] = b0[k]; beb1[k] = b1[k]; }
      }
    }
  }
  real dmax = R_MAX(R_MAX(ldist[0], ldist[1]), R_MAX(ldist[2], ldist[3]));
  int finite = best_edge > K(-1e29);
  int edge = dmax < K(0) ? (finite && best_edge > dmax - K(1e-6)) : (finite && best_edge < K(0));
  edge = edge && !separating;
  if (edge) {
    real ca[3], cb[3];
    mm_segment_segment(bea0, bea1, beb0, beb1, ca, cb);
    ldist[0] = best_edge; ldist[1] = K(1); ldist[2] = K(1); ldist[3] = K(1);
    for (int i = 0; i < 4; i++)
      for (int k = 0; k < 3; k++) lpos[i * 3 + k] = K(0.5) * (ca[k] + cb[k]);
    for (int k = 0; k < 3; k++) lnrm[k] = best_eaxis[k];
  }
  // back to world coordinates
  for (int i = 0; i < 4; i++) {
    dist[i] = ldist[i];
    for (int k = 0; k < 3; k++)
      pos[i * 3 + k] = posb[k] + matb[k * 3] * lpos[i * 3] + matb[k * 3 + 1] * lpos[i * 3 + 1] + matb[k * 3 + 2] * lpos[i * 3 + 2];
  }
  for (int k = 0; k < 3; k++) nrm[k] = matb[k * 3] * lnrm[0] + matb[k * 3 + 1] * lnrm[1] + matb[k * 3 + 2] * lnrm[2];
}

FN void geom_pose(TP Work& w, int body, TP const real* gpos, TP const real* gquat, TP real* pos, TP real* mat) {
  real q[4];
  quat_rot(pos, w.xquat + body * 4, gpos);
  for (int k = 0; k < 3; k++) pos[k] += w.xpos[body * 3 + k];
  quat_mul(q, w.xquat + body * 4, gquat);
  quat_to_mat(mat, q);
}

// Do two oriented boxes overlap? (separating-axis test over the 15 candidate axes)
// Boxes: centre c, half extents h, orientation = row-major rotation matrix m (world = m @ local).
FN int obb_overlap(TP const real* ca, TP const real* ma, TP const real* ha, TP const real* cb, TP const real* mb,
                   TP const real* hb, real margin) {
  real R[9], A[9], t[3], d[3];
  for (int k = 0; k < 3; k++) d[k] = cb[k] - ca[k];
  for (int i = 0; i < 3; i++) {
    t[i] = ma[i] * d[0] + ma[3 + i] * d[1] + ma[6 + i] * d[2];
    for (int j = 0; j < 3; j++) {
      R[i * 3 + j] = ma[i] * mb[j] + ma[3 + i] * mb[3 + j] + ma[6 + i] * mb[6 + j];
      A[i * 3 + j] = R_ABS(R[i * 3 + j]) + K(1e-6);
    }
  }
  real ea[3], eb[3];
  for (int k = 0; k < 3; k++) { ea[k] = ha[k] + margin; eb[k] = hb[k]; }
  for (int i = 0; i < 3; i++)
    if (R_ABS(t[i]) > ea[i] + eb[0] * A[i * 3] + eb[1] * A[i * 3 + 1] + eb[2] * A[i * 3 + 2]) return 0;
  for (int j = 0; j < 3; j++)
    if (R_ABS(t[0] * R[j] + t[1] * R[3 + j] + t[2] * R[6 + j]) > ea[0] * A[j] + ea[1] * A[3 + j] + ea[2] * A[6 + j] + eb[j]) return 0;
  for (int i = 0; i < 3; i++) {
    int i1 = (i + 1) % 3, i2 = (i + 2) % 3;
    for (int j = 0; j < 3; j++) {
      int j1 = (j + 1) % 3, j2 = (j + 2) % 3;
      real ra = ea[i1] * A[i2 * 3 + j] + ea[i2] * A[i1 * 3 + j];
      real rb = eb[j1] * A[i * 3 + j2] + eb[j2] * A[i * 3 + j1];
      if (R_ABS(t[i2] * R[i1 * 3 + j] - t[i1] * R[i2 * 3 + j]) > ra + rb) return 0;
    }
  }
  return 1;
}

FN void collide_mm(TP Work& w) {
  for (int q = 0; q < NMM; q++) {
    // sides are stored with the hull that has fewer vertices first, as MJX orders them
    int sw = mm_swapped[q];
    int body_a = sw ? mm_body2[q] : mm_body1[q];
    int body_b = sw ? mm_body1[q] : mm_body2[q];
    real posa[3], mata[9], posb[3], matb[9], gp[3], gq[4];
    for (int k = 0; k < 3; k++) gp[k] = mm_gpos1[q * 3 + k];
    for (int k = 0; k < 4; k++) gq[k] = mm_gquat1[q * 4 + k];
    geom_pose(w, body_a, gp, gq, posa, mata);
    for (int k = 0; k < 3; k++) gp[k] = mm_gpos2[q * 3 + k];
    for (int k = 0; k < 4; k++) gq[k] = mm_gquat2[q * 4 + k];
    geom_pose(w, body_b, gp, gq, posb, matb);
    // oriented bounding boxes of the two hulls
    real ca[3], cb[3], ha[3], hb[3];
    for (int k = 0; k < 3; k++) {
      ca[k] = posa[k] + mata[k * 3] * mm_center1[q * 3] + mata[k * 3 + 1] * mm_center1[q * 3 + 1] + mata[k * 3 + 2] * mm_center1[q * 3 + 2];
      cb[k] = posb[k] + matb[k * 3] * mm_center2[q * 3] + matb[k * 3 + 1] * mm_center2[q * 3 + 1] + matb[k * 3 + 2] * mm_center2[q * 3 + 2];
      ha[k] = mm_half1[q * 3 + k]; hb[k] = mm_half2[q * 3 + k];
    }
    if (!obb_overlap(ca, mata, ha, cb, matb, hb, R_MAX(mm_margin[q], K(0)) + K(1e-4))) {
      for (int i = 0; i < 4; i++) w.mm_dist[q * 4 + i] = K(1);
      continue;
    }
    real nrm[3];
    convex_convex(mm_mesh1[q], mm_mesh2[q], posa, mata, posb, matb, w.mm_dist + q * 4, w.mm_pos + q * 12, nrm);
    for (int k = 0; k < 3; k++) w.mm_n[q * 3 + k] = sw ? -nrm[k] : nrm[k];
  }
}
#endif

// ---------------------------------------------------------- constraints

FN void kbi(TP const real* solref, TP const real* solimp, real pos, TP real* k, TP real* b, TP real* imp) {
  real timeconst = R_MAX(solref[0], K(2) * opt_timestep);  // refsafe
  real dampratio = solref[1];
  real dmin = R_MIN(R_MAX(solimp[0], MJ_MINIMP), MJ_MAXIMP);
  real dmax = R_MIN(R_MAX(solimp[1], MJ_MINIMP), MJ_MAXIMP);
  real width = R_MAX(MJ_MINVAL, solimp[2]);
  real mid = R_MIN(R_MAX(solimp[3], MJ_MINIMP), MJ_MAXIMP);
  real power = R_MAX(K(1), solimp[4]);
  real kk = K(1) / (dmax * dmax * timeconst * timeconst * dampratio * dampratio);
  real bbv = K(2) / (dmax * timeconst);
  if (solref[0] <= K(0)) kk = -solref[0] / (dmax * dmax);
  if (solref[1] <= K(0)) bbv = -solref[1] / dmax;
  real x = R_ABS(pos) / width;
  real ia, ib;
  real omx = R_MAX(K(1) - x, K(0));
  if (power == K(2)) {
    ia = (K(1) / mid) * x * x;
    ib = K(1) - (K(1) / (K(1) - mid)) * omx * omx;
  } else {
    ia = (K(1) / R_POW(mid, power - K(1))) * R_POW(x, power);
    ib = K(1) - (K(1) / R_POW(K(1) - mid, power - K(1))) * R_POW(omx, power);
  }
  real iy = x < mid ? ia : ib;
  real im = dmin + iy * (dmax - dmin);
  im = R_MIN(R_MAX(im, dmin), dmax);
  if (x > K(1)) im = dmax;
  *k = kk; *b = bbv; *imp = im;
}

// Only rows that can act this step are built: friction loss on every dof that
// has it, joint limits that are violated, contact points that penetrate. (MJX
// keeps the others as rows with a zero Jacobian, which contribute nothing.)
//
// A contact row's Jacobian entry for dof d is dir . (lin_d + ang_d x off),
// with [ang_d, lin_d] = cdof[d] and off the contact point relative to the
// root's centre of mass. That equals g . cdof[d] with the wrench
// g = [off x dir, dir], so each row is stored as six numbers and applied
// through one pass over the foot's dof chain shared by all of its rows.
FN void make_constraint(TP Work& w, PARP par) {
  real k, b, imp;
  real sr[2], si[5];
  for (int d = 0; d < NV; d++) w.frictionloss[d] = par[P_FRICTIONLOSS + d];
  for (int i = 0; i < NFRIC; i++) w.fr_aref[i] = -fric_b[i] * w.qvel[fric_dof[i]];

  // Every limit keeps its slot, with zeros when the joint is inside its
  // range, so the solver's loops over them have fixed bounds. (A compacted
  // list with a run-time count was miscompiled by Metal: residuals written
  // in a loop bounded by a value read from memory were lost.)
  for (int i = 0; i < NLIM; i++) {
    real q = w.qpos[lim_qposadr[i]];
    real dmin = q - par[P_LIM_RANGE + i * 2], dmax = par[P_LIM_RANGE + i * 2 + 1] - q;
    real pos = R_MIN(dmin, dmax) - lim_margin[i];
    if (pos < K(0)) {
      int d = lim_dof[i];
      real s = dmin < dmax ? K(1) : K(-1);
      for (int qq = 0; qq < 2; qq++) sr[qq] = lim_solref[i * 2 + qq];
      for (int qq = 0; qq < 5; qq++) si[qq] = lim_solimp[i * 5 + qq];
      kbi(sr, si, pos, &k, &b, &imp);
      real r = R_MAX(dof_invweight0[d] * (K(1) - imp) / imp, MJ_MINVAL);
      w.la_s[i] = s;
      w.la_D[i] = K(1) / r;
      w.la_aref[i] = -b * (s * w.qvel[d]) - k * imp * pos;
    } else {
      w.la_s[i] = K(0);
      w.la_D[i] = K(0);
      w.la_aref[i] = K(0);
    }
  }

  for (int p = 0; p < NPAIR; p++) {
    int root = body_rootid[pair_body[p]];
    real sv[6];
    int any = 0;
    for (int q = 0; q < 2; q++) sr[q] = pair_solref[p * 2 + q];
    for (int q = 0; q < 5; q++) si[q] = pair_solimp[p * 5 + q];
    // this environment's floor: friction, contact stiffness and damping, inverse weight
    real mu = par[P_CON + p * 4], ck = par[P_CON + p * 4 + 1], cb = par[P_CON + p * 4 + 2], cw = par[P_CON + p * 4 + 3];
    for (int ci = 0; ci < NPC; ci++) {
      int c = p * NPC + ci;
      real pos = w.con_dist[c] - pair_margin[p];
      if (!(pos < K(0))) { w.con_act[c] = 0; continue; }
      w.con_act[c] = 1;
      if (!any) { chain_dot6(pair_chain[p], w.cdof, w.qvel, sv); any = 1; }
      // the contact frame: the plane's for the four plane points, its own for a terrain point
      real frame[9];
      for (int q = 0; q < 9; q++) frame[q] = ci < 4 ? pair_frame[p * 9 + q] : w.ter_frame[(p * NTCS + (ci < 4 ? 0 : ci - 4)) * 9 + q];
      real off[3];
      for (int q = 0; q < 3; q++) off[q] = w.con_pos[c * 3 + q] - w.subtree_com[root * 3 + q];
      kbi(sr, si, pos, &k, &b, &imp);  // for the impedance; stiffness and damping are the environment's
      k = ck; b = cb;
      real r = R_MAX(cw * (K(1) - imp) / imp, MJ_MINVAL);
      w.con_D[c] = K(1) / r;
      for (int rr = 0; rr < 4; rr++) {
        int t = 1 + rr / 2;                                   // tangent 1 for rows 0,1; tangent 2 for rows 2,3
        real sgn = (rr % 2 == 0 ? K(1) : K(-1)) * mu;
        real dir[3], tq[3];
        for (int q = 0; q < 3; q++) dir[q] = frame[q] + sgn * frame[t * 3 + q];
        cross3(tq, off, dir);
        TP real* g = w.con_g + (c * 4 + rr) * 6;
        g[0] = tq[0]; g[1] = tq[1]; g[2] = tq[2]; g[3] = dir[0]; g[4] = dir[1]; g[5] = dir[2];
        real jqv = g[0] * sv[0] + g[1] * sv[1] + g[2] * sv[2] + g[3] * sv[3] + g[4] * sv[4] + g[5] * sv[5];
        w.con_aref[c * 4 + rr] = -b * jqv - k * imp * pos;
      }
    }
    w.pair_act[p] = any;
  }

#if NMM > 0
  // Mesh-vs-mesh contacts act on two moving bodies: the row is the same
  // wrench applied with opposite signs to the two dof chains (the dofs they
  // share cancel).
  for (int q = 0; q < NMM; q++) {
    int root = body_rootid[mm_body2[q]];
    real sv[6], sv1[6], frame[9];
    int any = 0;
    for (int ci = 0; ci < 4; ci++) {
      int c = q * 4 + ci;
      real pos = w.mm_dist[c] - mm_margin[q];
      if (!(pos < K(0))) { w.mm_act[c] = 0; continue; }
      w.mm_act[c] = 1;
      if (!any) {
        chain_dot6(mm_chain2[q], w.cdof, w.qvel, sv);
        chain_dot6(mm_chain1[q], w.cdof, w.qvel, sv1);
        for (int a = 0; a < 6; a++) sv[a] -= sv1[a];
        // MJX math.make_frame(normal)
        real a3[3], b3[3], c3[3];
        for (int a = 0; a < 3; a++) a3[a] = w.mm_n[q * 3 + a];
        real any_a = (a3[0] != K(0) || a3[1] != K(0) || a3[2] != K(0)) ? K(1) : K(0);
        normalize_n(a3, 3);
        if (a3[1] > K(-0.5) && a3[1] < K(0.5)) { b3[0] = K(0); b3[1] = K(1); b3[2] = K(0); }
        else { b3[0] = K(0); b3[1] = K(0); b3[2] = K(1); }
        real ab = a3[0] * b3[0] + a3[1] * b3[1] + a3[2] * b3[2];
        for (int a = 0; a < 3; a++) b3[a] -= a3[a] * ab;
        normalize_n(b3, 3);
        for (int a = 0; a < 3; a++) b3[a] *= any_a;
        cross3(c3, a3, b3);
        for (int a = 0; a < 3; a++) { frame[a] = a3[a]; frame[3 + a] = b3[a]; frame[6 + a] = c3[a]; }
        any = 1;
      }
      real off[3];
      for (int a = 0; a < 3; a++) off[a] = w.mm_pos[c * 3 + a] - w.subtree_com[root * 3 + a];
      for (int a = 0; a < 2; a++) sr[a] = mm_solref[q * 2 + a];
      for (int a = 0; a < 5; a++) si[a] = mm_solimp[q * 5 + a];
      kbi(sr, si, pos, &k, &b, &imp);
      real r = R_MAX(mm_invweight[q] * (K(1) - imp) / imp, MJ_MINVAL);
      w.mm_D[c] = K(1) / r;
      for (int rr = 0; rr < 4; rr++) {
        int t = 1 + rr / 2;
        real sgn = (rr % 2 == 0 ? K(1) : K(-1)) * mm_friction[q * 2 + (t - 1)];
        real dir[3], tq[3];
        for (int a = 0; a < 3; a++) dir[a] = frame[a] + sgn * frame[t * 3 + a];
        cross3(tq, off, dir);
        TP real* g = w.mm_g + (c * 4 + rr) * 6;
        g[0] = tq[0]; g[1] = tq[1]; g[2] = tq[2]; g[3] = dir[0]; g[4] = dir[1]; g[5] = dir[2];
        real jqv = g[0] * sv[0] + g[1] * sv[1] + g[2] * sv[2] + g[3] * sv[3] + g[4] * sv[4] + g[5] * sv[5];
        w.mm_aref[c * 4 + rr] = -b * jqv - k * imp * pos;
      }
    }
    w.mm_any[q] = any;
  }
#endif
}

// --------------------------------------------------------------- solver

// Row residuals (J a - aref) and row products (J v) live in flat arrays:
// friction rows, then joint-limit slots, then the contact rows. (Plain arrays
// on purpose: with these in a struct, Metal's compiler dropped the limit
// entries when one set was copied to another.)
#define NROWS (NFRIC + NLIM + NCROW + NMROW)
#define RL(n) (NFRIC + (n))
#define RC(r) (NFRIC + NLIM + (r))
#define RM(r) (NFRIC + NLIM + NCROW + (r))

// out = J v - aref * with_aref; zero for rows that cannot act.
FN void rows_apply(TP Work& w, TP const real* v, real with_aref, TP real* out) {
  for (int i = 0; i < NFRIC; i++) out[i] = v[fric_dof[i]] - with_aref * w.fr_aref[i];
  for (int n = 0; n < NLIM; n++) out[RL(n)] = w.la_s[n] * v[lim_dof[n]] - with_aref * w.la_aref[n];
  for (int r = 0; r < NCROW; r++) out[RC(r)] = K(0);
  for (int p = 0; p < NPAIR; p++) {
    if (!w.pair_act[p]) continue;
    real s[6];
    chain_dot6(pair_chain[p], w.cdof, v, s);
    for (int ci = 0; ci < NPC; ci++) {
      int c = p * NPC + ci;
      if (!w.con_act[c]) continue;
      for (int rr = 0; rr < 4; rr++) {
        TP const real* g = w.con_g + (c * 4 + rr) * 6;
        out[RC(c * 4 + rr)] = g[0] * s[0] + g[1] * s[1] + g[2] * s[2] + g[3] * s[3] + g[4] * s[4] + g[5] * s[5]
                            - with_aref * w.con_aref[c * 4 + rr];
      }
    }
  }
  for (int r = 0; r < NMROW; r++) out[RM(r)] = K(0);
#if NMM > 0
  for (int q = 0; q < NMM; q++) {
    if (!w.mm_any[q]) continue;
    real s[6], s1[6];
    chain_dot6(mm_chain2[q], w.cdof, v, s);
    chain_dot6(mm_chain1[q], w.cdof, v, s1);
    for (int a = 0; a < 6; a++) s[a] -= s1[a];
    for (int ci = 0; ci < 4; ci++) {
      int c = q * 4 + ci;
      if (!w.mm_act[c]) continue;
      for (int rr = 0; rr < 4; rr++) {
        TP const real* g = w.mm_g + (c * 4 + rr) * 6;
        out[RM(c * 4 + rr)] = g[0] * s[0] + g[1] * s[1] + g[2] * s[2] + g[3] * s[3] + g[4] * s[4] + g[5] * s[5]
                            - with_aref * w.mm_aref[c * 4 + rr];
      }
    }
  }
#endif
}

// Constraint cost for residuals `jar`.
FN real constraint_cost(TP Work& w, TP const real* jar) {
  real cost = K(0);
  for (int i = 0; i < NFRIC; i++) {
    real x = jar[i];
    real f = w.frictionloss[fric_dof[i]];
    real rf = fric_R[i] * f;
    if (f > K(0) && x <= -rf) cost += -K(0.5) * rf * f - f * x;
    else if (f > K(0) && x >= rf) cost += -K(0.5) * rf * f + f * x;
    else cost += K(0.5) * fric_D[i] * x * x;
  }
  for (int n = 0; n < NLIM; n++) {
    real x = jar[RL(n)];
    if (x < K(0)) cost += K(0.5) * w.la_D[n] * x * x;
  }
  for (int c = 0; c < NCON; c++) {
    if (!w.con_act[c]) continue;
    for (int rr = 0; rr < 4; rr++) {
      real x = jar[RC(c * 4 + rr)];
      if (x < K(0)) cost += K(0.5) * w.con_D[c] * x * x;
    }
  }
#if NMM > 0
  for (int c = 0; c < NMM * 4; c++) {
    if (!w.mm_act[c]) continue;
    for (int rr = 0; rr < 4; rr++) {
      real x = jar[RM(c * 4 + rr)];
      if (x < K(0)) cost += K(0.5) * w.mm_D[c] * x * x;
    }
  }
#endif
  return cost;
}

struct LSPoint { real alpha; real cost; real d0; real d1; };

// Cost along the search direction and its first two derivatives (MJX _LSPoint).
FN LSPoint ls_point(TP Work& w, TP const real* jar, TP const real* jv, real alpha, TP const real* quad_gauss) {
  real q0 = quad_gauss[0], q1 = quad_gauss[1], q2 = quad_gauss[2];
  for (int i = 0; i < NFRIC; i++) {
    real a = jar[i], v = jv[i], D = fric_D[i];
    real x = a + alpha * v;
    real f = w.frictionloss[fric_dof[i]];
    real rf = fric_R[i] * f;
    if (f > K(0) && x <= -rf) { q0 += f * (-K(0.5) * rf - a); q1 += -f * v; }
    else if (f > K(0) && x >= rf) { q0 += f * (-K(0.5) * rf + a); q1 += f * v; }
    else { q0 += D * K(0.5) * a * a; q1 += D * v * a; q2 += D * K(0.5) * v * v; }
  }
  for (int n = 0; n < NLIM; n++) {
    real a = jar[RL(n)], v = jv[RL(n)], D = w.la_D[n];
    if (a + alpha * v < K(0)) { q0 += D * K(0.5) * a * a; q1 += D * v * a; q2 += D * K(0.5) * v * v; }
  }
  for (int c = 0; c < NCON; c++) {
    if (!w.con_act[c]) continue;
    real D = w.con_D[c];
    for (int rr = 0; rr < 4; rr++) {
      real a = jar[RC(c * 4 + rr)], v = jv[RC(c * 4 + rr)];
      if (a + alpha * v < K(0)) { q0 += D * K(0.5) * a * a; q1 += D * v * a; q2 += D * K(0.5) * v * v; }
    }
  }
#if NMM > 0
  for (int c = 0; c < NMM * 4; c++) {
    if (!w.mm_act[c]) continue;
    real D = w.mm_D[c];
    for (int rr = 0; rr < 4; rr++) {
      real a = jar[RM(c * 4 + rr)], v = jv[RM(c * 4 + rr)];
      if (a + alpha * v < K(0)) { q0 += D * K(0.5) * a * a; q1 += D * v * a; q2 += D * K(0.5) * v * v; }
    }
  }
#endif
  LSPoint p;
  p.alpha = alpha;
  p.cost = alpha * alpha * q2 + alpha * q1 + q0;
  p.d0 = K(2) * alpha * q2 + q1;
  p.d1 = K(2) * q2 + (q2 == K(0) ? MJ_MINVAL : K(0));
  return p;
}

FN int in_bracket(real x, real y) { return ((x < y) && (y < K(0))) || ((x > y) && (y > K(0))); }

// ---- pieces of the generated solver (gen_solve.py), which follows the same algorithm as solve() below

// position-dependent impedance of a constraint (the `imp` of kbi)
FN real impedance(real pos, real dmin, real dmax, real width, real mid, real power) {
  real x = R_ABS(pos) / width;
  real omx = R_MAX(K(1) - x, K(0));
  real ia, ib;
  if (power == K(2)) {
    ia = (K(1) / mid) * x * x;
    ib = K(1) - (K(1) / (K(1) - mid)) * omx * omx;
  } else {
    ia = (K(1) / R_POW(mid, power - K(1))) * R_POW(x, power);
    ib = K(1) - (K(1) / R_POW(K(1) - mid, power - K(1))) * R_POW(omx, power);
  }
  real im = dmin + (x < mid ? ia : ib) * (dmax - dmin);
  im = R_MIN(R_MAX(im, dmin), dmax);
  return x > K(1) ? dmax : im;
}

// cost of a friction-loss row with residual x (rf = R * f, or huge when the dof has no friction loss)
FN real fric_cost(real x, real f, real rf, real D) {
  return x <= -rf ? -K(0.5) * rf * f - f * x : (x >= rf ? -K(0.5) * rf * f + f * x : K(0.5) * D * x * x);
}

// cost of a contact's four pyramid rows, whose residuals are base +- t1, base +- t2
FN real pyr_cost(real base, real t1, real t2, real D) {
  real x0 = R_MIN(base + t1, K(0)), x1 = R_MIN(base - t1, K(0)), x2 = R_MIN(base + t2, K(0)), x3 = R_MIN(base - t2, K(0));
  return K(0.5) * D * (x0 * x0 + x1 * x1 + x2 * x2 + x3 * x3);
}

// x <- x - Z inv(I + W U' Z) W U' x  (the Woodbury correction for one mesh-vs-mesh pair; U, Z are nv x 6)
FN void woodbury6(TP const real* U, TP const real* Z, TP const real* W, TP real* x) {
  real S[36], G[36], rhs[6], uy[6];
  for (int a = 0; a < 6; a++) {
    real acc = K(0);
    for (int d = 0; d < NV; d++) acc += U[d * 6 + a] * x[d];
    uy[a] = acc;
  }
  for (int a = 0; a < 6; a++) {
    real acc = K(0);
    for (int b = 0; b < 6; b++) acc += W[a * 6 + b] * uy[b];
    rhs[a] = acc;
  }
  for (int a = 0; a < 6; a++)
    for (int b = 0; b < 6; b++) {
      real acc = K(0);
      for (int d = 0; d < NV; d++) acc += U[d * 6 + a] * Z[d * 6 + b];
      G[a * 6 + b] = acc;
    }
  for (int a = 0; a < 6; a++)
    for (int b = 0; b < 6; b++) {
      real acc = a == b ? K(1) : K(0);
      for (int cc = 0; cc < 6; cc++) acc += W[a * 6 + cc] * G[cc * 6 + b];
      S[a * 6 + b] = acc;
    }
  // solve S t = rhs (Gaussian elimination with partial pivoting)
  for (int i = 0; i < 6; i++) {
    int piv = i;
    real big = R_ABS(S[i * 6 + i]);
    for (int r2 = i + 1; r2 < 6; r2++) if (R_ABS(S[r2 * 6 + i]) > big) { big = R_ABS(S[r2 * 6 + i]); piv = r2; }
    if (piv != i) {
      for (int cc = 0; cc < 6; cc++) { real tmp = S[i * 6 + cc]; S[i * 6 + cc] = S[piv * 6 + cc]; S[piv * 6 + cc] = tmp; }
      real tmp = rhs[i]; rhs[i] = rhs[piv]; rhs[piv] = tmp;
    }
    real inv = K(1) / S[i * 6 + i];
    for (int r2 = i + 1; r2 < 6; r2++) {
      real f = S[r2 * 6 + i] * inv;
      for (int cc = i; cc < 6; cc++) S[r2 * 6 + cc] -= f * S[i * 6 + cc];
      rhs[r2] -= f * rhs[i];
    }
  }
  for (int i = 5; i >= 0; i--) {
    real acc = rhs[i];
    for (int cc = i + 1; cc < 6; cc++) acc -= S[i * 6 + cc] * rhs[cc];
    rhs[i] = acc / S[i * 6 + i];
  }
  for (int d = 0; d < NV; d++) {
    real acc = K(0);
    for (int a = 0; a < 6; a++) acc += Z[d * 6 + a] * rhs[a];
    x[d] -= acc;
  }
}

// a line-search point from the cost and its first two derivatives at alpha (MJX _LSPoint)
FN LSPoint ls_pt(real alpha, real cost, real d0, real d1) {
  LSPoint p;
  p.alpha = alpha;
  p.cost = cost;
  p.d0 = d0;
  p.d1 = d1 + (d1 == K(0) ? MJ_MINVAL : K(0));
  return p;
}

/*GENERATED_STEP*/

// MJX solver.solve for the Newton solver with opt.iterations == 1: pick the
// better of the warm start and the unconstrained acceleration, take one
// Newton step from it with an exact line search.
FN void solve(TP Work& w) {
  real jar[NROWS], jar_w[NROWS], jv[NROWS];
  // candidate 1: unconstrained acceleration. M qacc_smooth = qfrc_smooth, so its Gauss term is zero.
  rows_apply(w, w.qacc_smooth, K(1), jar);
  real cost_smooth = constraint_cost(w, jar);
  // candidate 2: last step's acceleration
  mul_m(w.M, w.Ma, w.warm);
  rows_apply(w, w.warm, K(1), jar_w);
  real gauss = K(0);
  for (int d = 0; d < NV; d++) gauss += (w.Ma[d] - w.qfrc_smooth[d]) * (w.warm[d] - w.qacc_smooth[d]);
  gauss *= K(0.5);
  real cost_warm = constraint_cost(w, jar_w) + gauss;
  if (cost_warm < cost_smooth) {
    for (int d = 0; d < NV; d++) w.qacc[d] = w.warm[d];
    for (int i = 0; i < NROWS; i++) jar[i] = jar_w[i];
  } else {
    for (int d = 0; d < NV; d++) { w.qacc[d] = w.qacc_smooth[d]; w.Ma[d] = w.qfrc_smooth[d]; }
    gauss = K(0);
  }

  // forces, gradient and Hessian H = M + J' (D * active) J at the chosen point
  for (int d = 0; d < NV; d++) w.grad[d] = w.Ma[d] - w.qfrc_smooth[d];
  for (int i = 0; i < NM; i++) w.H[i] = w.M[i];
  for (int i = 0; i < NFRIC; i++) {
    int d = fric_dof[i];
    real x = jar[i];
    real f = w.frictionloss[d];
    real rf = fric_R[i] * f;
    if (f > K(0) && x <= -rf) { w.grad[d] -= f; }
    else if (f > K(0) && x >= rf) { w.grad[d] += f; }
    else { w.grad[d] += fric_D[i] * x; w.H[dof_Madr[d]] += fric_D[i]; }
  }
  for (int n = 0; n < NLIM; n++) {
    real x = jar[RL(n)];
    if (x < K(0)) {
      int d = lim_dof[n];
      w.grad[d] += w.la_s[n] * w.la_D[n] * x;
      w.H[dof_Madr[d]] += w.la_D[n];  // la_s is +-1
    }
  }
  for (int p = 0; p < NPAIR; p++) {
    if (!w.pair_act[p]) continue;
    real wr[6];      // net constraint wrench of this foot's active rows
    real W[36];      // sum of D g g' over them
    for (int q = 0; q < 6; q++) wr[q] = K(0);
    for (int q = 0; q < 36; q++) W[q] = K(0);
    int rows = 0;
    for (int ci = 0; ci < NPC; ci++) {
      int c = p * NPC + ci;
      if (!w.con_act[c]) continue;
      real D = w.con_D[c];
      for (int rr = 0; rr < 4; rr++) {
        real x = jar[RC(c * 4 + rr)];
        if (!(x < K(0))) continue;
        TP const real* g = w.con_g + (c * 4 + rr) * 6;
        real force = -D * x;
        for (int a = 0; a < 6; a++) {
          wr[a] += g[a] * force;
          real ga = g[a] * D;
          for (int bq = a; bq < 6; bq++) W[a * 6 + bq] += ga * g[bq];
        }
        rows++;
      }
    }
    if (rows) {
      for (int a = 1; a < 6; a++)
        for (int bq = 0; bq < a; bq++) W[a * 6 + bq] = W[bq * 6 + a];
      chain_add_t(pair_chain[p], w.cdof, wr, w.grad);
      chain_hess(pair_chain[p], w.cdof, W, w.H);
    }
  }
  real hinv[NV];
  factor_m(w.H, hinv);
  for (int d = 0; d < NV; d++) w.search[d] = w.grad[d];
  int solved = 0;
#if NMM > 0
  // Mesh-vs-mesh rows couple the two chains, which the tree-sparse Hessian
  // cannot hold. Their contribution is U W U' with U = (C2 - C1)' (nv x 6) and
  // W = sum of D g g', so they enter through the Woodbury identity:
  //   inv(H0 + U W U') x = y - Z inv(I + W U' Z) W U' y,  y = inv(H0) x,  Z = inv(H0) U
  // (one mesh-vs-mesh pair; model.py rejects models with more)
  for (int q = 0; q < NMM; q++) {
    if (!w.mm_any[q]) continue;
    real wr[6], W[36];
    for (int a = 0; a < 6; a++) wr[a] = K(0);
    for (int a = 0; a < 36; a++) W[a] = K(0);
    int rows = 0;
    for (int ci = 0; ci < 4; ci++) {
      int c = q * 4 + ci;
      if (!w.mm_act[c]) continue;
      real D = w.mm_D[c];
      for (int rr = 0; rr < 4; rr++) {
        real x = jar[RM(c * 4 + rr)];
        if (!(x < K(0))) continue;
        TP const real* g = w.mm_g + (c * 4 + rr) * 6;
        real force = -D * x;
        for (int a = 0; a < 6; a++) {
          wr[a] += g[a] * force;
          for (int bq = 0; bq < 6; bq++) W[a * 6 + bq] += g[a] * D * g[bq];
        }
        rows++;
      }
    }
    if (!rows) continue;
    // gradient: grad -= (C2 - C1)' wr
    real nwr[6];
    for (int a = 0; a < 6; a++) nwr[a] = -wr[a];
    chain_add_t(mm_chain2[q], w.cdof, wr, w.grad);
    chain_add_t(mm_chain1[q], w.cdof, nwr, w.grad);
    for (int d = 0; d < NV; d++) w.search[d] = w.grad[d];
    solve_m(w.H, hinv, w.search);                 // y
    real U[NV * 6], Z[NV * 6], col[NV];
    for (int i = 0; i < NV * 6; i++) U[i] = K(0);
    chain_add_cols(mm_chain2[q], w.cdof, K(1), U);
    chain_add_cols(mm_chain1[q], w.cdof, K(-1), U);
    for (int a = 0; a < 6; a++) {
      for (int d = 0; d < NV; d++) col[d] = U[d * 6 + a];
      solve_m(w.H, hinv, col);
      for (int d = 0; d < NV; d++) Z[d * 6 + a] = col[d];
    }
    real S[36], rhs[6], uy[6];
    for (int a = 0; a < 6; a++) {
      real acc = K(0);
      for (int d = 0; d < NV; d++) acc += U[d * 6 + a] * w.search[d];
      uy[a] = acc;
    }
    for (int a = 0; a < 6; a++) {
      real acc = K(0);
      for (int bq = 0; bq < 6; bq++) acc += W[a * 6 + bq] * uy[bq];
      rhs[a] = acc;
    }
    real G[36];
    for (int a = 0; a < 6; a++)
      for (int bq = 0; bq < 6; bq++) {
        real acc = K(0);
        for (int d = 0; d < NV; d++) acc += U[d * 6 + a] * Z[d * 6 + bq];
        G[a * 6 + bq] = acc;
      }
    for (int a = 0; a < 6; a++)
      for (int bq = 0; bq < 6; bq++) {
        real acc = a == bq ? K(1) : K(0);
        for (int cc = 0; cc < 6; cc++) acc += W[a * 6 + cc] * G[cc * 6 + bq];
        S[a * 6 + bq] = acc;
      }
    // solve S t = rhs (Gaussian elimination with partial pivoting)
    for (int i = 0; i < 6; i++) {
      int piv = i;
      real big = R_ABS(S[i * 6 + i]);
      for (int r2 = i + 1; r2 < 6; r2++) if (R_ABS(S[r2 * 6 + i]) > big) { big = R_ABS(S[r2 * 6 + i]); piv = r2; }
      if (piv != i) {
        for (int cc = 0; cc < 6; cc++) { real tmp = S[i * 6 + cc]; S[i * 6 + cc] = S[piv * 6 + cc]; S[piv * 6 + cc] = tmp; }
        real tmp = rhs[i]; rhs[i] = rhs[piv]; rhs[piv] = tmp;
      }
      real inv = K(1) / S[i * 6 + i];
      for (int r2 = i + 1; r2 < 6; r2++) {
        real f = S[r2 * 6 + i] * inv;
        for (int cc = i; cc < 6; cc++) S[r2 * 6 + cc] -= f * S[i * 6 + cc];
        rhs[r2] -= f * rhs[i];
      }
    }
    for (int i = 5; i >= 0; i--) {
      real acc = rhs[i];
      for (int cc = i + 1; cc < 6; cc++) acc -= S[i * 6 + cc] * rhs[cc];
      rhs[i] = acc / S[i * 6 + i];
    }
    for (int d = 0; d < NV; d++) {
      real acc = K(0);
      for (int a = 0; a < 6; a++) acc += Z[d * 6 + a] * rhs[a];
      w.search[d] -= acc;
    }
    solved = 1;
  }
#endif
  if (!solved) solve_m(w.H, hinv, w.search);
  real snorm = K(0);
  for (int d = 0; d < NV; d++) { w.search[d] = -w.search[d]; snorm += w.search[d] * w.search[d]; }
  snorm = R_SQRT(snorm);

  // line search along the Newton direction
  real gtol = opt_tolerance * opt_ls_tolerance * snorm * stat_meaninertia * K(NV);
  mul_m(w.M, w.mv, w.search);
  rows_apply(w, w.search, K(0), jv);
  real quad_gauss[3];
  real sMa = K(0), sqs = K(0), smv = K(0);
  for (int d = 0; d < NV; d++) { sMa += w.search[d] * w.Ma[d]; sqs += w.search[d] * w.qfrc_smooth[d]; smv += w.search[d] * w.mv[d]; }
  quad_gauss[0] = gauss; quad_gauss[1] = sMa - sqs; quad_gauss[2] = K(0.5) * smv;

  LSPoint p0 = ls_point(w, jar, jv, K(0), quad_gauss);
  LSPoint lo = ls_point(w, jar, jv, p0.alpha - p0.d0 / p0.d1, quad_gauss);
  LSPoint hi;
  if (lo.d0 < p0.d0) { hi = p0; } else { hi = lo; lo = p0; }
  int swap = 1;
  for (int it = 0; it < OPT_LS_ITERATIONS; it++) {
    int done = !swap || ((lo.d0 < K(0)) && (lo.d0 > -gtol)) || ((hi.d0 > K(0)) && (hi.d0 < gtol));
    if (done) break;
    LSPoint lo_next = ls_point(w, jar, jv, lo.alpha - lo.d0 / lo.d1, quad_gauss);
    LSPoint hi_next = ls_point(w, jar, jv, hi.alpha - hi.d0 / hi.d1, quad_gauss);
    LSPoint mid = ls_point(w, jar, jv, K(0.5) * (lo.alpha + hi.alpha), quad_gauss);
    int s1 = in_bracket(lo.d0, lo_next.d0); if (s1) lo = lo_next;
    int s2 = in_bracket(lo.d0, mid.d0); if (s2) lo = mid;
    int s3 = in_bracket(lo.d0, hi_next.d0); if (s3) lo = hi_next;
    int s4 = in_bracket(hi.d0, hi_next.d0); if (s4) hi = hi_next;
    int s5 = in_bracket(hi.d0, mid.d0); if (s5) hi = mid;
    int s6 = in_bracket(hi.d0, lo_next.d0); if (s6) hi = lo_next;
    swap = s1 || s2 || s3 || s4 || s5 || s6;
  }
  int improved = (lo.cost < p0.cost) || (hi.cost < p0.cost);
  real alpha = lo.cost < hi.cost ? lo.alpha : hi.alpha;
  if (improved)
    for (int d = 0; d < NV; d++) w.qacc[d] += alpha * w.search[d];
}

// ---------------------------------------------------------- integration

FN void euler(TP Work& w) {
  for (int d = 0; d < NV; d++) w.qvel[d] += opt_timestep * w.qacc[d];
  for (int j = 0; j < NJNT; j++) {
    int qa = jnt_qposadr[j], da = jnt_dofadr[j];
    if (jnt_type[j] == 0) {
      for (int k = 0; k < 3; k++) w.qpos[qa + k] += opt_timestep * w.qvel[da + k];
      real v[3], q[4], qr[4];
      for (int k = 0; k < 3; k++) v[k] = w.qvel[da + 3 + k];
      real nrm = normalize_n(v, 3);
      real hang = K(0.5) * opt_timestep * nrm;
      real s = R_SIN(hang);
      q[0] = R_COS(hang); q[1] = v[0] * s; q[2] = v[1] * s; q[3] = v[2] * s;
      quat_mul(qr, w.qpos + qa + 3, q);
      normalize_n(qr, 4);
      for (int k = 0; k < 4; k++) w.qpos[qa + 3 + k] = qr[k];
    } else {
      w.qpos[qa] += opt_timestep * w.qvel[da];
    }
  }
}

// -------------------------------------------------------------- sensors

FN void site_pose(TP Work& w, int s, TP real* pos, TP real* mat, TP real* quat) {
  int b = site_bodyid[s];
  real t3[3], t4[4];
  for (int k = 0; k < 3; k++) t3[k] = site_pos[s * 3 + k];
  quat_rot(pos, w.xquat + b * 4, t3);
  for (int k = 0; k < 3; k++) pos[k] += w.xpos[b * 3 + k];
  for (int k = 0; k < 4; k++) t4[k] = site_quat[s * 4 + k];
  quat_mul(quat, w.xquat + b * 4, t4);
  quat_to_mat(mat, quat);
}

// world-frame angular and linear velocity (or acceleration) of a site from a com-based spatial vector
FN void site_spatial(TP Work& w, int s, TP const real* pos, TP const real* vec, TP real* ang, TP real* lin) {
  int b = site_bodyid[s];
  int root = body_rootid[b];
  real dif[3], cr[3];
  for (int k = 0; k < 3; k++) dif[k] = pos[k] - w.subtree_com[root * 3 + k];
  cross3(cr, dif, vec + b * 6);
  for (int k = 0; k < 3; k++) { ang[k] = vec[b * 6 + k]; lin[k] = vec[b * 6 + 3 + k] - cr[k]; }
}

FN void mat_t_vec(TP real* r, TP const real* m, TP const real* v) {
  real x = m[0] * v[0] + m[3] * v[1] + m[6] * v[2];
  real y = m[1] * v[0] + m[4] * v[1] + m[7] * v[2];
  real z = m[2] * v[0] + m[5] * v[1] + m[8] * v[2];
  r[0] = x; r[1] = y; r[2] = z;
}

FN void sensors(TP Work& w, TP real* sens) {
  // body accelerations including the solved joint accelerations (rne_postconstraint)
  for (int k = 0; k < 3; k++) { w.cacc[k] = K(0); w.cacc[3 + k] = -w.gravity[k]; }
  for (int b = 1; b < NBODY; b++) {
    int pb = body_parent[b];
    for (int k = 0; k < 6; k++) w.cacc[b * 6 + k] = w.cacc[pb * 6 + k];
    for (int i = 0; i < body_dofnum[b]; i++) {
      int d = body_dofadr[b] + i;
#ifdef MM_GENERATED
      int ka = dof_axis[d] * 6;
      for (int k = 0; k < 6; k++) w.cacc[b * 6 + k] += w.cdof_dotA[ka + k] * w.qvel[d] + w.cdofA[ka + k] * w.qacc[d];
#else
      for (int k = 0; k < 6; k++) w.cacc[b * 6 + k] += w.cdof_dot[d * 6 + k] * w.qvel[d] + w.cdof[d * 6 + k] * w.qacc[d];
#endif
    }
  }
  real pos[3], mat[9], quat[4], ang[3], lin[3], aang[3], alin[3], t3[3], u3[3];
/*SENSOR_CODE*/
}

// ------------------------------------------------------------- one step

// Advances the state in `w` by one physics step. Sensors are written (from
// the pre-integration state, as MuJoCo does) when `sens` is not null.
// ter, tenv: see collide (any valid pointers when NTC is 0).
FN void physics_step(TP Work& w, PARP par, PARP ter, PARP tenv, TP real* sens, int want_sensors) {
#ifdef MM_GENERATED
  // code generated for this model (gen.py, gen_solve.py); it calls collide()
  gen_step(w, par, ter, tenv, want_sensors);
#else
  // the generic reference implementation of the same stages
  fwd_position(w, par);
  fwd_velocity(w, par);
  collide(w, ter, tenv);
#if NMM > 0
  collide_mm(w);
#endif
  make_constraint(w, par);
#ifdef SERVO
  servo_pre(w, par);
#endif
  fwd_acceleration(w, par);
  solve(w);
#ifdef SERVO
  servo_post(w, par);
#endif
#endif
  if (want_sensors) sensors(w, sens);
  for (int d = 0; d < NV; d++) w.warm[d] = w.qacc[d];
  euler(w);
}
