## About RIVER-PLAST

RIVER-PLAST is a tool to estimate where suspended microplastics and macrolitter (including plastic and non-plastic items) are distributed through the water column and to convert concentrations measured at single or multiple depths into concentrations representative of the whole water column and load


The tool has two workflows:

**Sample design** supports field work planning. It predicts vertical profiles for selected flow conditions and plastic populations, allowing users to compare proposed sampling depths and the fractions expected to be captured or missed.

**Sample correction** supports analysis after field work. Users upload river flow, sampling-depth, sampled-volume, and plastic-count data. The tool estimates captured (or missed) fractions, depth-average concentrations, and plastic load for each sample.

RIVER-PLAST provides first-order estimates of vertical concentration profiles for suspended plastics. It does not consider plastics transported as surface load or bed load.

The model assumes uniform flow conditions and that particles are in equilibrium with the supplied flow conditions. It may therefore be less suitable for rivers where concentration profiles struggle to develop, such as those with uneven or rocky beds or highly variable flow conditions.

Depth-average concentration and load estimates assume that the sampled particles are representative of the particles supplied to the water column. This assumption may be more limiting for macrolitter than microplastics, as macrolitter can travel as discrete, intermittently supplied items.

Samples collected at one location across a river may not represent concentrations across its full width.  Any estimated load therefore assumes that the supplied concentrations and modelled vertical profiles are representative of the cross-section.

The model does not represent biofouling, surface tension effects, wind, vegetation, aggregation, or spatial variation in particle supply.



## Methods

### Vertical distribution model

RIVER-PLAST adapts the Rouse profile, originally developed to describe the vertical distribution of suspended sediment in turbulent flow. For sinking particles, the concentration profile is:

<div class="equation"><span class="fraction"><span><i>C</i>(<i>z</i>)</span><span><i>C</i>(<i>a</i><sub>bed</sub>)</span></span> = [<span class="fraction"><span>(<i>H</i>−<i>z</i>)/<i>z</i></span><span>(<i>H</i>−<i>a</i><sub>bed</sub>)/<i>a</i><sub>bed</sub></span></span>]<sup>β</sup></div>

where *C(z)* is concentration at height *z* above the bed, *H* is water depth, and <i>a</i><sub>bed</sub> is a near-bed reference height. For buoyant particles, RIVER-PLAST uses a mirrored surface-referenced profile, with reference depth <i>a</i><sub>surf</sub>, so concentration increases towards the surface.

<i>a</i><sub>bed</sub> and <i>a</i><sub>surf</sub> define the lower and upper limits of the modelled suspended water column. They exclude the near-bed and near-surface zones, where the Rouse profile is not applicable. By default, <i>a</i><sub>bed</sub> is 0.05 and <i>a</i><sub>surf</sub> is 0.01 of water depth. Both can be changed in the Advanced tab.

The Rouse number, β, governs the shape of the predicted profile:

<div class="equation">β = <span class="fraction"><span><i>w</i></span><span>κ<i>u</i><sub>*</sub></span></span></div>

where *w* is settling or rising velocity, κ = 0.41 is the von Kármán constant, and <i>u</i><sub>*</sub> is shear velocity. 

A β value close to 0 produces a more uniform vertical profile. As β departs from 0, plastics become increasingly concentrated towards either the riverbed or surface, depending on their buoyancy. Sinking plastics have β > 0, whereas rising plastics have β < 0.

<figure>
<img src="figures/figures/rouse_profile_diagram.png" alt="Rouse concentration profiles for sinking and buoyant plastics at different Rouse numbers" style="width: 100%; max-width: 100%; height: auto; display: block; margin: 0 auto;">
<figcaption>Rouse concentration profiles for sinking and buoyant plastics at different Rouse numbers (β). Dotted lines mark <i>a</i><sub>bed</sub> and <i>a</i><sub>surf</sub>.</figcaption>
</figure>

### Flow conditions

Users enter river width (*W*), average depth (*H*), and slope (*S*). In Sample correction, discharge (*Q*) is also used to estimate load. The tool estimates hydraulic radius for a rectangular channel as:

<div class="equation"><i>R</i> = <span class="fraction"><span><i>W H</i></span><span><i>W</i> + 2<i>H</i></span></span></div>

Shear velocity is calculated as:

<div class="equation"><i>u</i><sub>*</sub> = √(<i>g R S</i>)</div>

where *g* is gravitational acceleration. A directly entered shear velocity overrides the calculated value.

### Microplastics

In Sample design, users can define a typical or target microplastic population. The typical population uses a log-uniform 20–5,000 µm size range, a 50:50 fibre-to-fragment ratio, and the default polymer mixture. It is based on distribution data from [Kooi et al. (2019)](https://doi.org/10.1021/acs.estlett.9b00379).

Users can also define a target population by selecting the particle size distribution, fibre-to-fragment ratio, and polymer mixture. RIVER-PLAST generates a population of 5,000 microplastics from these settings.

Polymer densities are based on the [MaTCH web tool](https://hannahhapich.shinyapps.io/match/) ([Hapich et al., 2024](https://doi.org/10.1021/acs.est.4c02406)). The settling or rising velocity of each generated particle is calculated using the equations of [Dietrich (1982)](https://doi.org/10.1029/WR018i006p01615), [Goral et al. (2023)](https://doi.org/10.1016/j.envres.2023.115783), and [Yu et al. (2022)](https://doi.org/10.1016/j.marpolbul.2022.113449). The mean of the three velocity estimates is used to calculate the Rouse number.

Together with the selected flow conditions, the Rouse number is used to predict each particle’s vertical distribution through the water column. The predicted profiles are then used to estimate the fraction captured or missed by the selected sampling depth interval.

For uploaded samples in Sample correction, the tool instead uses each recorded particle's measured size and fibre or fragment category, together with the density of its identified polymer ([Hapich et al., 2024](https://doi.org/10.1021/acs.est.4c02406)). A Corey shape factor is sampled for each particle from the distribution used for its shape category; it is an estimate, not a measured particle-specific shape factor. The three velocity equations are applied to each particle and their mean is used for its Rouse number.

### Macrolitter

The macrolitter options represent the 24 most common River-OSPAR litter items observed in rivers, accounting for approximately 80% of total litter ([Lofty et al., 2026](https://doi.org/10.1021/acs.est.5c13126)). The top-five option provides a quick starting selection for macrolitter. Individual items and grouped litter classes can also be selected.

Settling and rising velocity data are taken from [Lofty et al. (2026)](https://doi.org/10.31223/X5TF4V). These velocities, together with the selected flow conditions, are used to predict each item’s vertical distribution and the fraction captured or missed by the selected sampling depth interval. Each velocity record within a selected item or class has equal weight in the profile calculation.

### Predicted profiles

Each plotted line is the median predicted profile across the selected microplastic particles or macrolitter velocity records.

The plotted profiles are normalised to their own maximum concentration. They therefore show predicted vertical shape, rather than absolute concentration at each depth. On the x-axis, 1 is the maximum predicted concentration, 0.5 is half of that maximum, and 0.1 is 10% of that maximum.

### Sampling fractions

For each particle or macrolitter velocity record, the captured fraction is the integrated modelled concentration within the chosen sampled depth interval, divided by the integrated concentration over the full modelled water column:

<div class="equation"><i>F</i><sub>capture</sub> = <span class="fraction"><span>∫<sub>sample</sub> <i>C</i>(<i>z</i>) d<i>z</i></span><span>∫<sub>water column</sub> <i>C</i>(<i>z</i>) d<i>z</i></span></span></div>

<figure>
<img src="figures/figures/capture_fraction_diagram.png" alt="Diagram showing the sampled interval and integrated concentration profile used to calculate the captured fraction" style="width: 50%; max-width: 100%; height: auto; display: block; margin: 0 auto;">
<figcaption>Calculation of the captured fraction for one concentration profile. The dark green area represents the sampled interval; both green areas together represent the modelled water column.</figcaption>
</figure>

The missed fraction is 1 − <i>F</i><sub>capture</sub>. Where more than one sampling depth is used, RIVER-PLAST integrates each interval separately. Gaps between intervals are not treated as sampled, and overlapping intervals are counted once.

### Variability in estimates

Values in brackets show the 25th–75th percentile range representing variability among modelled particles or macrolitter velocity records for each fraction. The range is not a confidence interval and does not include all sources of uncertainty.

### Concentration correction

For a **single sampled depth**, the estimated depth-average concentration is:

<div class="equation"><i>C</i><sub>depth-average</sub> = <i>C</i><sub>measured</sub> <span class="fraction"><span><i>f</i><sub>sampled depth</sub></span><span><i>F</i><sub>capture</sub></span></span></div>

where <i>f</i><sub>sampled depth</sub> is the fraction of the modelled water-column depth covered by the sample. The sampled-depth and captured fractions are both relative to the modelled zone. For a uniform profile, the correction factor is 1.

For example, if you sampled 20% of the modelled depth (*f* = 0.2) but captured 60% of the plastics (*F* = 0.6), your measured concentration is higher than the modelled-zone average, so the tool reduces it.

If you sampled 20% of the modelled depth but captured only 5% of the plastics, the tool increases the measured concentration because most plastics were predicted to be outside the sampled layer.

For **multiple-depth sampling**, concentrations are corrected using a volume-weighted depth-stratified calculation. For one modelled profile and each sampling interval *i*, the tool uses its sampled volume *V*<sub>i</sub>, sampled-depth fraction *f*<sub>i</sub>, and modelled capture fraction *F*<sub>i</sub>:

<div class="equation"><i>C</i><sub>depth-average</sub> = <span class="fraction"><span>Σ<i>N</i><sub>i</sub></span><span>Σ[<i>V</i><sub>i</sub> <i>F</i><sub>i</sub>/<i>f</i><sub>i</sub>]</span></span></div>

where *N*<sub>i</sub> is the count measured in interval *i*.

For example, suppose the particles share one modelled profile and two samples were taken simultaneously between 20% and 40%, and 70% and 90%, of the water column, each sampling 1 m³ of water:

- Near the surface, at *z/H* = 0.7–0.9: *f* = 0.2/0.94, *F* = 0.6, and 30 particles in 1 m³.
- Near the bed, at *z/H* = 0.2–0.4: *f* = 0.2/0.94, *F* = 0.1, and 5 particles in 1 m³.

With the default modelled depth of 0.94H, the tool calculates a profile-adjusted effective sampled volume: (1 × 0.6 / (0.2/0.94)) + (1 × 0.1 / (0.2/0.94)) = 3.29 m³.

It then divides the total count by this effective volume: 35 particles / 3.29 m³ ≈ 10.6 particles/m³.

The estimated modelled-zone average concentration is therefore approximately 10.6 particles/m³. This approach uses each depth sample separately, rather than treating the full range between the shallowest and deepest samples as continuously sampled. Samples entirely outside the modelled zone are excluded. If a sample interval crosses a model boundary, the tool withholds the sample's calculations because the count and volume cannot be separated between zones.

For uploaded microplastics, the tool applies the correction for each recorded particle to that particle's share of the measured concentration, then adds the corrected contributions. For macrolitter, it applies corrections to each item's measured concentration using its available velocity records, then combines the item contributions. For macrolitter, it reports the median and 25th–75th percentile range of the combined estimates. The microplastic total uses one estimated shape factor and one resulting profile per particle; it is not a propagated uncertainty range.

The tool withholds the total concentration and load if a microplastic particle or a positive-concentration macrolitter type has a median captured fraction below 5%.

### Plastic load estimation

When discharge is supplied, RIVER-PLAST estimates suspended load by combining the predicted concentration profile with a logarithmic velocity profile. The velocity profile gives more weight to concentrations at depths where the water is moving faster. The resulting velocity-weighted concentration is multiplied by discharge:

<div class="equation">Load = <i>Q</i> <span class="fraction"><span>∫ <i>C</i>(<i>z</i>)<i>u</i>(<i>z</i>) d<i>z</i></span><span>∫ <i>u</i>(<i>z</i>) d<i>z</i></span></span></div>

where <i>u</i>(<i>z</i>) is the estimated water velocity at height <i>z</i>. Both integrals cover the zone between the bed and surface reference limits. The tool combines the predicted plastic concentration profile with an estimated profile of downstream water velocity to calculate a velocity-weighted concentration. This is multiplied by discharge to estimate suspended load. Estimating surface load and bed load requires further calculations that are not currently included in the tool.

Load estimates assume that the sampled vertical is representative across the river width. Lateral variation is not accounted for.

The velocity profile is proportional to ln(<i>z</i>/<i>z</i><sub>0</sub>), where <i>z</i><sub>0</sub> is the roughness length. Users provide <i>d</i><sub>50</sub>, the median bed grain size, in metres in the Flow sheet. The tool estimates grain roughness as <i>k</i><sub>s</sub> = 2.5<i>d</i><sub>50</sub>, a relationship listed in the [HEC-RAS sediment technical reference](https://www.hec.usace.army.mil/software/hec-ras/documentation/HEC-RAS_2D_Sediment_Technical_Reference.pdf), and sets <i>z</i><sub>0</sub> = <i>k</i><sub>s</sub>/30. The grain-roughness estimate does not include additional roughness from bedforms.

<figure>
<img src="figures/figures/sus_transport.png" alt="Illustrative concentration, water velocity and suspended transport profiles with near-bed and near-surface zones shaded" style="width: 50%; max-width: 100%; height: auto; display: block; margin: 0 auto;">
<figcaption>Illustrative concentration and downstream water velocity profiles for sinking particles, and their product, suspended transport. The curves are individually scaled. The shaded near-bed and near-surface zones lie outside the modelled suspended water column; the tool does not calculate bedload or surface load separately.</figcaption>
</figure>


### Sampling correction workbook

The example workbook shows the required structure needed for input into the tool.

The Flow sheet contains river conditions for each sample, including <i>d</i><sub>50</sub> in metres. 

The Sample sheet contains one or more intervals for each `sample_id`. Enter `sample_z_min_m` and `sample_z_max_m` as the lower and upper heights above the riverbed in metres, along with the sampled volume. Each `sampled_volume_m3` must be a number greater than zero. The tool divides the heights by the river depth for that sample to calculate relative height, *z/H*. A `sampling_depth_id` identifies each separate depth interval.

The `microplastics` and `macroplastic` sheets contain the corresponding records. Each record must have a `river_id`, `sample_id` and `sampling_depth_id` that match a row in the Sample sheet. Each microplastic row represents one particle. Data from OpenSpecy or MaTCH can be transferred into the required RIVER-PLAST workbook format.

For each microplastic size group, the measured concentration is the number of uploaded particles in that group divided by the total sampled volume. The tool uses those recorded particles to estimate the vertical correction for that group. Size-group limits include the lower bound and exclude the upper bound, except that 5,000 µm is included in the largest group.

The `advanced` sheet contains the `a_bed` and `a_surf` reference offsets used for the uploaded workbook.

When a workbook is uploaded, RIVER-PLAST produces one set of profiles and results for each `sample_id`. 
The results table and exported workbook report captured and missed fractions, measured concentration, depth-average concentration, and load for the total and available fractions.

### Interpretation and limitations

RIVER-PLAST is most suitable for approximately steady, laterally mixed flow and freely suspended particles. The model also assumes that the selected particle class is sufficiently available throughout the water column. Finding a single litter item at one depth does not necessarily mean that many similar items occur elsewhere in the water column.

## References

Dietrich, W. E. (1982). Settling velocity of natural particles. *Water Resources Research*, *18*(6), 1615–1626. DOI: [10.1029/WR018i006p01615](https://doi.org/10.1029/WR018i006p01615).

Goral, K. D., Guler, H. G., Larsen, B. E., Carstensen, S., Christensen, E. D., Kerpen, N. B., Schlurmann, T. and Fuhrman, D. R. (2023). Settling velocity of microplastic particles having regular and irregular shapes. *Environmental Research*, *228*, 115783. DOI: [10.1016/j.envres.2023.115783](https://doi.org/10.1016/j.envres.2023.115783).

Hapich, H., Cowger, W. and Gray, A. B. (2024). Microplastics and trash cleaning and harmonization (MaTCH): Semantic data ingestion and harmonization using artificial intelligence. *Environmental Science & Technology*, *58*(46), 20502–20512. DOI: [10.1021/acs.est.4c02406](https://doi.org/10.1021/acs.est.4c02406).

Kooi, M. and Koelmans, A. A. (2019). Simplifying microplastic via continuous probability distributions for size, shape, and density. *Environmental Science & Technology Letters*, *6*(9), 551–557. DOI: [10.1021/acs.estlett.9b00379](https://doi.org/10.1021/acs.estlett.9b00379).

Lofty, J., Rebai, D., Valero, D. and Franca, M. J. (2026). The shapes and sizes of macroplastics and other litter in rivers. *Environmental Science & Technology*, *60*(9), 7370–7379. DOI: [10.1021/acs.est.5c13126](https://doi.org/10.1021/acs.est.5c13126).

Lofty, J., Valero, D. and Franca, M. J. (2026). *Settling and Rising Dynamics of River Litter*. EarthArXiv. DOI: [10.31223/X5TF4V](https://doi.org/10.31223/X5TF4V).

Rouse, H. (1939). *An analysis of sediment transportation in the light of fluid turbulence*. United States Department of Agriculture, Soil Conservation Service, SCS-TP-25. Presented at the Annual Meeting of the American Society of Civil Engineers, New York City. [CaltechAUTHORS](https://authors.library.caltech.edu/records/9we10-nep55).

Yu, Z., Yang, G. and Zhang, W. (2022). A new model for the terminal settling velocity of microplastics. *Marine Pollution Bulletin*, *176*, 113449. DOI: [10.1016/j.marpolbul.2022.113449](https://doi.org/10.1016/j.marpolbul.2022.113449).
