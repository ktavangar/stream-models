# AAU spur paper: figure captions (AAS style, LaTeX-ready)

## fig1_overview

Overview of the Atlas--Aliqa Uma (AAU) stream in Gaia DR4 + DES. (a) Members of the full-DES mixture model: stream members ($p_{\rm stream}>0.5$, 1,276 stars, blue) and off-track members ($p_{\rm off}>0.5$, 65 stars, vermillion), over proper-motion-selected field stars (grey). (b) Model sky density of the stream plus off-track components, with the off-track component alone shown as vermillion contours and the fitted stream track as a dashed line. The two significant off-track features are marked: the newly detected spur at $\phi_1\approx+5.9^\circ$, $\sim0.7^\circ$ above the track, and the known kink at $\phi_1\approx-11^\circ$.

## fig2_spur_zoom

The spur. (a) Zoom on $1.5^\circ<\phi_1<9.5^\circ$: proper-motion-selected field stars (grey), stream members (blue), off-track members (vermillion diamonds), the fitted stream track (solid) with $\pm0.3^\circ$ (dotted), and the spur box ($4.5^\circ<\phi_1<6.8^\circ$, $0.4^\circ$--$1.2^\circ$ above the track; dashed). (b) Data-only profile perpendicular to the track of the proper-motion-selected stars at $4.5^\circ<\phi_1<6.8^\circ$ (black, Poisson errors) and in the same band elsewhere along the stream ($-1^\circ<\phi_1<4.5^\circ$ and $7^\circ<\phi_1<11^\circ$, scaled to the same $\phi_1$ length; dashed). The spur band (shaded) holds 30 stars against 20.3 expected ($2.1\sigma$). It is separated from the stream by a gap at $0.3^\circ$--$0.5^\circ$.

## fig3_kinematics

Kinematics of the spur relative to the stream at the same $\phi_1$. (a, b) Gaia DR4 proper motions relative to the fitted stream track for on-track stream members (black; $p_{\rm stream}>0.5$, $4.5^\circ<\phi_1<6.8^\circ$, $N=53$ with proper motions) and spur members (red; $p_{\rm off}>0.5$, $>0.3^\circ$ above the track, $N=22$ with proper motions). Dashed lines mark the inverse-variance weighted means, and $\Delta$ is their difference (spur $-$ stream). (c, d) Model posteriors (1000 draws) of the stream track at the spur's $\phi_1=5.8^\circ$ (black) and of the off-track component's node-weighted mean over the spur (red), both relative to the median stream track. $\Delta$ gives the median offset with its 16th--84th percentile range. In all panels $\Delta$ is also given as a tangential velocity at the spur's distance (21.3\,kpc). None of the spur members has a radial velocity, because they are fainter than the S5 limit.

## fig4_cmd

DES colour--magnitude diagrams at $4.5^\circ<\phi_1<6.8^\circ$ of (a) on-track stream members (167) and (b) spur members (39). Filled symbols have Gaia DR4 proper motions and open symbols do not. Grey points are colour--magnitude-selected field stars $>1.5^\circ$ from the track. The line is the isochrone used in the selection, shifted by $(\Delta(g-r),\Delta g)=(0.05,0.18)$ and placed at the distance modulus of the track at $\phi_1=5.5^\circ$ ($16.71$). The spur members follow the stream's sequence at the same distance.

## fig5_dr3_vs_dr4

Why the spur is detected in Gaia DR4 and not DR3. (a) $\mu_{\phi_1}$ uncertainty against $G$ for the DR4 spur members in DR3 (open squares, 18 of 39 with proper motions, median $0.73$\,mas\,yr$^{-1}$) and DR4 (filled diamonds, 22 of 39, median $0.19$\,mas\,yr$^{-1}$). (b, c) Proper motions of the same stars relative to the stream track in DR3 and DR4, over field stars at the same $\phi_1$ ($4.5^\circ$--$6.8^\circ$, $|\Delta\phi_2|>1.5^\circ$). In DR4, 14 of 22 lie within $0.3$\,mas\,yr$^{-1}$ of the track; in DR3, 1 of 18 does.

## fig6_robustness

Robustness of the spur. (a, b) Model off-track density near the spur for the baseline lattice (977 nodes) and a $1.5\times$ finer lattice (2,178 nodes). Crosses mark the nodes, diamonds the off-track members, and the box is the spur box of Fig.~2. The summed $p_{\rm off}$ in the box is 67 (28 stars with $p_{\rm off}>0.5$) and 61 (23 stars), respectively. (c, d) A model-independent selection: proper motions within $0.5$\,mas\,yr$^{-1}$ of the \citet{Li2021} track in both components and the colour--magnitude cut, with no spatial cut, in DR4 and DR3. The spur box of Fig.~2 holds 21 stars against 10.2 expected from the same band elsewhere in DR4 ($3.4\sigma$), and 6 against 7.3 in DR3.

## fig7_aau_on_sky (fig:aau_on-sky)

\textit{(a)}: Recovered density distribution of the AAU stream. The overdense region at $\phi_1 \simeq 6^\circ$ is the newly found spur. \textit{(b)}: Stars with membership probability $p_{\rm stream}+p_{\rm off}\geq0.25$, coloured by that probability. \textit{(c)}: The high probability stream members in color--absolute magnitude space. The on-stream stars in the spur region are small black circles and the spur stars are larger blue diamonds. [2026-12-06: panel (c) is the former fig:cmd (fig10_cmd_absmag); panel (b) no longer uses a $p>0.5$ cut.]

## fig8_phi2_density (fig:phi2_density)

The black curve is the model's recovered density as a function of $\phi_2 - \phi_{2,{\rm track}}$ in the spur region. In red is the histogram showing distribution of high probability members. [Plotted: $4.5^\circ<\phi_1<6.8^\circ$, both in stars per $0.1^\circ$, unscaled.]

## fig9_vel_dist (fig:vel_dist)

\textit{(a, b)}: Histograms of the mean proper motion for the stream and the spur from our model posterior. We obtain this by creating a proper motion spline from each posterior sample and evaluating $\mu_{\phi_1}$ and $\mu_{\phi_2}$ at $\phi_1\approx5.8^\circ$ (the spur). \textit{(c)}: Proper motions of the high probability members of the stream ($p_{\rm stream}>0.5$, $4.5^\circ<\phi_1<6.8^\circ$) and the spur ($p_{\rm off}>0.5$), with their 1D distributions on each axis. The inset gives the model's mean proper motion and intrinsic dispersion of each. [2026-12-06: the $v_r$ panel was dropped. Spur dispersion = total dispersion of the weighted off-track node mixture; stream dispersion = the track's intrinsic width at the spur.]

## fig10_cmd_absmag (fig:cmd)

The high probability stream members in color-absolute magnitude space. The on-stream stars in the spur region are small black circles and the spur stars are larger blue diamonds.

## fig11_aau_on_sky_sump (variant of fig:aau_on-sky)

\textit{Top}: Recovered density distribution of the AAU stream. The overdense region at $\phi_1 \simeq 6^\circ$ is the newly found spur. \textit{Bottom}: Summed membership probability, $\Sigma(p_{\rm stream}+p_{\rm off})$, of all stars in each $0.2^\circ\times0.1^\circ$ pixel.

## fig12_phi2_density_sump (variant of fig:phi2_density)

The black curve is the model's recovered density as a function of $\phi_2 - \phi_{2,{\rm track}}$ in the spur region ($4.5^\circ<\phi_1<6.8^\circ$). In red is the summed membership probability, $\Sigma(p_{\rm stream}+p_{\rm off})$, of all stars in each bin.

## fig13_simple_cut_full

A model-independent selection over the whole AAU footprint in Gaia DR4 + DES. (a) Stars with proper motions within $0.25$\,mas\,yr$^{-1}$ of the \citet{Li2021} track in both components that also pass the colour--magnitude cut (shifted isochrone or BHB box), with no spatial cut (491 stars); the dashed line is the \citet{Li2021} track, and the dashed outline is the spur box of Fig.~2, which holds 13 stars against 5.1 expected from the same band elsewhere ($3.5\sigma$). (b, c) $\mu_{\phi_1}$ and $\mu_{\phi_2}$ against $\phi_1$ for colour--magnitude-selected stars (grey), with the $\pm0.25$\,mas\,yr$^{-1}$ band around the track (shaded) and the stars passing both cuts (blue). (d) Colour--absolute magnitude diagram, $M_g = g_0 - {\rm DM}(\phi_1)$, of the proper-motion-selected stars (grey), with the isochrone cut (lines at its minimum width, $\pm0.075$\,mag), the BHB box, and the stars passing both cuts (blue).

## gd1_aau (fig:gd1_aau)

Two panels showing the AAU (top) and GD-1 (bottom) high probability members near each stream's spur. Both panels are plotted on the same physical scale, with the $\phi_1$ coordinate plotted as a second x-axis. The GD-1 high probability members are taken from the \citet{Tavangar:2025} catalog with $p_{\rm memb}>0.5$. [Plotted: AAU members with $p_{\rm stream}+p_{\rm off}>0.5$, off-track members ($p_{\rm off}>0.5$) as vermillion diamonds, projected at $d=21.6$\,kpc; GD-1 at $d=7.8$\,kpc (Valluri+24 distance modulus at $\phi_1=-30^\circ$). x is $(\phi_1-\phi_{1,\rm spur})\,d$ with $\phi_{1,\rm spur}=5.8^\circ$ (AAU) and $-30^\circ$ (GD-1); y is $\phi_2\,d$; equal kpc per inch in x and y in both panels. Dashed: fitted AAU track and PB18 GD-1 track.]

## fig14_dr3_density_pms

\textit{Left}: The recovered density distribution of AAU when the same model is run on Gaia DR3 data. There is no sign of a spur here. \textit{Right}: The proper motions relative to the DR4 stream track, including uncertainties, of high probability spur members plotted using Gaia DR3 data (black open circles) and Gaia DR4 data (red diamonds). [Spur members: the DR4 run's $p_{\rm off}>0.5$ members, matched to DR3 on the DES ID; members without a proper motion in a release are omitted (Dec 6 dr4\_run: 18 of 39 in DR3, 22 of 39 in DR4). The arrow marks the DR4 spur centre; the dashed lines mark the DR4 stream track, evaluated at each star's $\phi_1$.]
