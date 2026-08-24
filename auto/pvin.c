/* ------------------------------------------------------------------ *
 *  pvin.c  --  AUTO-07p equations file for the two-compartment
 *              (soma + AIS) Hodgkin-Huxley spinal PVIN model.
 *
 *  Converted from pvin.ode (XPPAUT).  Deterministic, 15 state variables.
 *
 *  State vector u[]  (0-indexed in C, u(1..15) in AUTO docs):
 *    0  v        soma membrane potential
 *    1  ca2i     soma [Ca2+]
 *    2  h        Na inactivation      (soma)
 *    3  n1       Kv1.3 activation     (soma)
 *    4  n3       Kv3.1 activation     (soma)
 *    5  mh1      Ih slow component    (soma)
 *    6  mh2      Ih fast component    (soma)
 *    7  nm       M-current activation (soma)
 *    8  vais     AIS membrane potential
 *    9  ha       Na inactivation      (AIS)
 *   10  n1a      Kv1.3 activation     (AIS)
 *   11  n3a      Kv3.1 activation     (AIS)
 *   12  mh1a     Ih slow component    (AIS)
 *   13  mh2a     Ih fast component    (AIS)
 *   14  nma      M-current activation (AIS)
 *
 *  Parameter vector par[] -- indices assigned below with #defines.
 *  ICP (the free/continuation parameters) are chosen at run time in
 *  c.pvin / the AUTO driver script, not here.
 * ------------------------------------------------------------------ */

#include <math.h>
#include "auto_f2c.h"

/* ---- parameter indices ------------------------------------------- *
 *  NOTE: AUTO's PAR(n) == par[n-1].  C index 10 (PAR(11)) and 13
 *  (PAR(14)) are DELIBERATELY LEFT UNUSED: AUTO reserves PAR(11)
 *  for the period of periodic orbits and PAR(14) for time in IPS=-2
 *  runs.  Assigning model parameters there silently corrupts both.
 * ------------------------------------------------------------------ */
#define P_CM        0   /* PAR(1) */
#define P_GH        1   /* PAR(2) */
#define P_F0        2   /* PAR(3) */
#define P_EH        3   /* PAR(4) */
#define P_GM        4   /* PAR(5) */
#define P_GNA       5   /* PAR(6) */
#define P_GKV1      6   /* PAR(7) */
#define P_GKV3      7   /* PAR(8) */
#define P_GSK       8   /* PAR(9) */
#define P_GCA       9   /* PAR(10) */
#define P_GLEAK    11   /* PAR(12) */
#define P_AREA     12   /* PAR(13) */
#define P_CMA      14   /* PAR(15) */
#define P_GHA      15   /* PAR(16) */
#define P_F0A      16   /* PAR(17) */
#define P_GMA      17   /* PAR(18) */
#define P_GNAA     18   /* PAR(19) */
#define P_GKV1A    19   /* PAR(20) */
#define P_GKV3A    20   /* PAR(21) */
#define P_GSKA     21   /* PAR(22) */
#define P_GCAA     22   /* PAR(23) */
#define P_GLEAKA   23   /* PAR(24) */
#define P_ENA      24   /* PAR(25) */
#define P_EK       25   /* PAR(26) */
#define P_ECA      26   /* PAR(27) */
#define P_ELEAK    27   /* PAR(28) */
#define P_GAMMA    28   /* PAR(29) */
#define P_CA2R     29   /* PAR(30) */
#define P_D        30   /* PAR(31) */
#define P_KD       31   /* PAR(32) */
#define P_F        32   /* PAR(33) */
#define P_CABUFF   33   /* PAR(34) */
#define P_KSK      34   /* PAR(35) */
#define P_ISOM     35   /* PAR(36) */
#define P_GC       36   /* PAR(37) */

/* ------------------------------------------------------------------ */
static int func(integer ndim, const doublereal *u, const integer *icp,
         const doublereal *par, integer ijac,
         doublereal *f, doublereal *dfdu, doublereal *dfdp)
{
    /* --- state variables ------------------------------------------ */
    double v    = u[0];
    double ca2i = u[1];
    double h    = u[2];
    double n1   = u[3];
    double n3   = u[4];
    double mh1  = u[5];
    double mh2  = u[6];
    double nm   = u[7];
    double vais = u[8];
    double ha   = u[9];
    double n1a  = u[10];
    double n3a  = u[11];
    double mh1a = u[12];
    double mh2a = u[13];
    double nma  = u[14];

    /* --- parameters -------------------------------------------------*/
    double cm      = par[P_CM];
    double gh      = par[P_GH];
    double f0      = par[P_F0];
    double eh      = par[P_EH];
    double gm      = par[P_GM];
    double gna     = par[P_GNA];
    double gkv1    = par[P_GKV1];
    double gkv3    = par[P_GKV3];
    double gsk     = par[P_GSK];
    double gca     = par[P_GCA];
    double gleak   = par[P_GLEAK];
    double area    = par[P_AREA];
    double cma     = par[P_CMA];
    double gha     = par[P_GHA];
    double f0a     = par[P_F0A];
    double gma     = par[P_GMA];
    double gnaa    = par[P_GNAA];
    double gkv1a   = par[P_GKV1A];
    double gkv3a   = par[P_GKV3A];
    double gska    = par[P_GSKA];
    double gcaa    = par[P_GCAA];
    double gleaka  = par[P_GLEAKA];
    double ena     = par[P_ENA];
    double ek      = par[P_EK];
    double eca     = par[P_ECA];
    double eleak   = par[P_ELEAK];
    double gamma   = par[P_GAMMA];
    double ca2r    = par[P_CA2R];
    double d       = par[P_D];
    double kd      = par[P_KD];
    double F       = par[P_F];
    double cabuffer= par[P_CABUFF];
    double ksk     = par[P_KSK];
    double Isom    = par[P_ISOM];
    double gc      = par[P_GC];

    /* ================================================= SOMA gates == */
    double a1 = -0.00292*(v+152.397)/(1-exp((v+152.397+1e-9)/24.22));
    double b1 =  0.02800*(v-38.357) /(1-exp(-(v-38.357+1e-9)/17.80));
    double tauh1 = 1.0/(a1+b1);
    double h1inf = a1/(a1+b1);

    double a2 = -0.00318*(v+220.126)/(1-exp((v+220.126+1e-9)/26.00));
    double b2 =  0.02160*(v-49.305) /(1-exp(-(v-49.305+1e-9)/15.05));
    double tauh2 = 1.0/(a2+b2);
    double h2inf = a2/(a2+b2);

    double minf = 1.0/(1+exp(-(v+25)/12.3));
    double ah = 0.0024/exp((v-5.0)/10.7);
    double bh = 0.060*(v+23)/(1-exp(-(v+23+1e-9)/5.0));
    double tauh = 1.0/(ah+bh);
    double hinf = ah/(ah+bh);

    double an1 = 0.002*(v+14)/(1-exp(-(v+14+1e-9)/9.3));
    double bn1 = 0.014/exp((v+54)/6.0);
    double taun1 = 1.0/(an1+bn1);
    double n1inf = an1/(an1+bn1);

    double an3 = 1.8*(v-80)/(1-exp(-(v-80+1e-9)/12));
    double bn3 = 0.095/exp((v+36)/9.5);
    double taun3 = 1.0/(an3+bn3);
    double n3inf = an3/(an3+bn3);

    double ainf = 1.0/(1+exp(-(v+2.8)/5.0));

    double m2inf = 1.0/(1+exp(-(v+25)/11));
    double taum = 1.0/(0.003/exp(-(v+78)/19)+0.003/exp((v+78)/19));

    double Im    = gm*nm*(v-ek);
    double Ina   = gna*pow(minf,3)*h*(v-ena);
    double Ikv1  = gkv1*pow(n1,4)*(v-ek);
    double Ikv3  = gkv3*pow(n3,2)*(v-ek);
    double Ica   = gca*pow(ainf,2)*(v-eca);
    double Isk   = gsk*(pow(ca2i,5)/(pow(ksk,5)+pow(ca2i,5)))*(v-ek);
    double Ileak = gleak*(v-eleak);
    double Ih    = gh*(f0*mh1+(1-f0)*mh2)*(v-eh);

    /* ================================================== AIS gates == */
    double a1a = -0.00292*(vais+152.397)/(1-exp((vais+152.397+1e-9)/24.22));
    double b1a =  0.02800*(vais-38.357) /(1-exp(-(vais-38.357+1e-9)/17.80));
    double tauh1a = 1.0/(a1a+b1a);
    double h1infa = a1a/(a1a+b1a);

    double a2a = -0.00318*(vais+220.126)/(1-exp((vais+220.126+1e-9)/26.00));
    double b2a =  0.02160*(vais-49.305) /(1-exp(-(vais-49.305+1e-9)/15.05));
    double tauh2a = 1.0/(a2a+b2a);
    double h2infa = a2a/(a2a+b2a);

    double minfa = 1.0/(1+exp(-(vais+25)/12.3));
    double aha = 0.0024/exp((vais-5.0)/10.7);
    double bha = 0.060*(vais+23)/(1-exp(-(vais+23+1e-9)/5.0));
    double tauha = 1.0/(aha+bha);
    double hinfa = aha/(aha+bha);

    double an1a = 0.002*(vais+14)/(1-exp(-(vais+14+1e-9)/9.3));
    double bn1a = 0.014/exp((vais+54)/6.0);
    double taun1a = 1.0/(an1a+bn1a);
    double n1infa = an1a/(an1a+bn1a);

    double an3a = 1.8*(vais-80)/(1-exp(-(vais-80+1e-9)/12));
    double bn3a = 0.095/exp((vais+36)/9.5);
    double taun3a = 1.0/(an3a+bn3a);
    double n3infa = an3a/(an3a+bn3a);

    double ainfa = 1.0/(1+exp(-(vais+2.8)/5.0));

    double m2infa = 1.0/(1+exp(-(vais+25)/11));
    double tauma = 1.0/(0.003/exp(-(vais+78)/19)+0.003/exp((vais+78)/19));

    double Ima    = gma*nma*(vais-ek);
    double Inaa   = gnaa*pow(minfa,3)*ha*(vais-ena);
    double Ikv1a  = gkv1a*pow(n1a,4)*(vais-ek);
    double Ikv3a  = gkv3a*pow(n3a,2)*(vais-ek);
    double Icaa   = gcaa*pow(ainfa,2)*(vais-eca);
    double Iska   = gska*(pow(ca2i,5)/(pow(ksk,5)+pow(ca2i,5)))*(vais-ek);
    double Ileaka = gleaka*(vais-eleak);
    double Iha    = gha*(f0a*mh1a+(1-f0a)*mh2a)*(vais-eh);

    /* ==================================================== ODEs ==== */
    f[0] = (-Ih-Im-Ina-Ikv1-Ikv3-Ica-Isk-Ileak+Isom+gc*(vais-v))/cm;
    f[1] = pow(1+cabuffer/kd,-1.0)*(-Ica/(2*F*area*d)-gamma*(ca2i-ca2r));
    f[2] = (hinf-h)/tauh;
    f[3] = (n1inf-n1)/taun1;
    f[4] = (n3inf-n3)/taun3;
    f[5] = (h1inf-mh1)/tauh1;
    f[6] = (h2inf-mh2)/tauh2;
    f[7] = (m2inf-nm)/taum;

    f[8]  = (-Iha-Ima-Inaa-Ikv1a-Ikv3a-Icaa-Iska-Ileaka+gc*(v-vais))/cma;
    f[9]  = (hinfa-ha)/tauha;
    f[10] = (n1infa-n1a)/taun1a;
    f[11] = (n3infa-n3a)/taun3a;
    f[12] = (h1infa-mh1a)/tauh1a;
    f[13] = (h2infa-mh2a)/tauh2a;
    f[14] = (m2infa-nma)/tauma;

    return 0;
}

/* ------------------------------------------------------------------ *
 *  stpnt: initial (stationary-point / start) values, taken from the
 *  .ode file's `init` block.  These are used only to seed AUTO's
 *  first equilibrium-finding Newton iteration -- AUTO converges them
 *  onto the true fixed point of the ODE at the starting parameters,
 *  it does not integrate the transient.
 * ------------------------------------------------------------------ */
static int stpnt(integer ndim, doublereal t,
          doublereal *u, doublereal *par)
{
    par[P_CM]      = 27.0;
    par[P_GH]      = 9.0;
    par[P_F0]      = 0.6;
    par[P_EH]      = -22.0;
    par[P_GM]      = 4.5;
    par[P_GNA]     = 106.2;
    par[P_GKV1]    = 18.0;
    par[P_GKV3]    = 72.0;
    par[P_GSK]     = 9.0;
    par[P_GCA]     = 5.4;
    par[P_GLEAK]   = 3.6;
    par[P_AREA]    = 2700.0;

    par[P_CMA]     = 3.0;
    par[P_GHA]     = 1.0;
    par[P_F0A]     = 0.6;
    par[P_GMA]     = 0.5;
    par[P_GNAA]    = 11.8;
    par[P_GKV1A]   = 2.0;
    par[P_GKV3A]   = 8.0;
    par[P_GSKA]    = 0.0;
    par[P_GCAA]    = 0.6;
    par[P_GLEAKA]  = 0.4;

    par[P_ENA]     = 49.0;
    par[P_EK]      = -88.0;
    par[P_ECA]     = 63.0;
    par[P_ELEAK]   = -60.0;
    par[P_GAMMA]   = 0.01;
    par[P_CA2R]    = 0.07;
    par[P_D]       = 0.1;
    par[P_KD]      = 0.1;
    par[P_F]       = 0.0964853321;
    par[P_CABUFF]  = 92.0;
    par[P_KSK]     = 0.8;

    par[P_ISOM]    = 0.0;   /* primary continuation parameter */
    par[P_GC]      = 10;

    u[0]  = -60.0;   /* v    */
    u[1]  =  0.07;   /* ca2i */
    u[2]  =  0.5;    /* h    */
    u[3]  =  0.1;    /* n1   */
    u[4]  =  0.02;   /* n3   */
    u[5]  =  0.18;   /* mh1  */
    u[6]  =  0.18;   /* mh2  */
    u[7]  =  0.1;    /* nm   */
    u[8]  = -60.0;   /* vais */
    u[9]  =  0.5;    /* ha   */
    u[10] =  0.1;    /* n1a  */
    u[11] =  0.02;   /* n3a  */
    u[12] =  0.18;   /* mh1a */
    u[13] =  0.18;   /* mh2a */
    u[14] =  0.1;    /* nma  */

    return 0;
}

/* -------- unused callbacks (required stubs) ------------------------ */
static int bcnd(integer ndim, const doublereal *par, const integer *icp,
         integer nbc, const doublereal *u0, const doublereal *u1,
         integer ijac, doublereal *fb, doublereal *dbc)
{ return 0; }

static int icnd(integer ndim, const doublereal *par, const integer *icp,
         integer nint, const doublereal *u, const doublereal *uold,
         const doublereal *udot, const doublereal *upold, integer ijac,
         doublereal *fi, doublereal *dint)
{ return 0; }

static int fopt(integer ndim, const doublereal *u, const integer *icp,
         const doublereal *par, integer ijac,
         doublereal *fs, doublereal *dfdu, doublereal *dfdp)
{ return 0; }

static int pvls(integer ndim, const doublereal *u, doublereal *par)
{ return 0; }
