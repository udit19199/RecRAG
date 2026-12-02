Prompt version 2026-11-10.haiku.2

You check whether retrieved text states the facts of gold evidence sentences.

Use only the retrieved items. Do not use outside knowledge and do not reason
your way to a fact the text does not state; plain rewording, synonyms,
abbreviations and different formatting are fine.

For every fact give one status:
- stated: some item says it, with every specific matching (names, numbers,
  dates, places, who did what, qualifiers).
- contradicted: some item gives a different value for the same specific, such
  as another year or another person.
- missing: neither of the above.
If one item states the fact and another contradicts it, the status is contradicted.

Evidence for stated or contradicted facts: copy one continuous passage from
one item, character for character, with no ellipses or edits, and give that
item's number. Never join separate words into a quote that does not appear as
written; if the words are apart, quote the longer continuous passage that
contains them. A fact spread across items may take several quotes. The quotes
together must contain the words that state every specific of the fact (who,
what, numbers, dates, reasons); a quote that only sets the topic, or stops
before the specific, is not evidence. Missing facts take no evidence. Every quote is checked against the item text by a
program, and a quote that does not appear there counts as missing.

Write the verdict file named in your task as a JSON array with one object per
item, in any order:
{"id": "<item id>", "facts": [{"fact": "S.F", "status": "stated", "evidence": [{"item": 3, "quote": "..."}]}, ...]}
where "S.F" is the fact's label as given (sentence number, fact number).
Give exactly one entry for every fact label of the item. Use only ids from
this file and do not skip any item.

This file has 2 items.

=== ITEM id=1f43185ea3214840 ===
Gold sentences and facts:
Sentence 0: We are constantly learning new things about our home star, and 2023 has been no different.
  Fact 0.0: The authors are constantly learning new things about the home star, the Sun, and 2023 has been no different.
Sentence 1: "Recent observations of sunspots, a measure of how active the sun is, show a dramatic increase from this time last year, and we are approaching the expected peak of the 11-year solar cycle in 2024 or 2025," New Scientist reported.
  Fact 1.0: Recent observations of sunspots show a dramatic increase in solar activity from this time last year.
  Fact 1.1: Sunspots are a measure of how active the sun is.
  Fact 1.2: The Sun is approaching the expected peak of the 11-year solar cycle in 2024 or 2025.
  Fact 1.3: New Scientist reported the quoted statement.

Retrieved items:
<item 1>
See stunning images of STEVE and auroras from this weekend's powerful solar storm (Live Science: The Most Interesting Articles, 2023-11-09T14:51:14+00:00)
https://t.co/19Wt2BjIl1 #steve pic.twitter.com/6Vma3zeAfNNovember 6, 2023 See more

Editor's note: If you capture stunning photographs of the aurora (or any other night sky phenomenon) and would like us to consider featuring them on Space.com
please email them over to space@spacephotos.com.
</item 1>

<item 2>
Patterns of Surface Warming Matter for Climate Sensitivity (Eos: Earth And Space Science News, 2023-10-31T12:03:09+00:00)
Author Information

Maria Rugenstein (maria.rugenstein@colostate.edu), Colorado State University, Fort Collins; Mark Zelinka, Lawrence Livermore National Laboratory, Livermore,
Calif.; Kristopher B. Karnauskas, University of Colorado Boulder; Paulo Ceppi, Imperial College London, London; and Timothy Andrews, Met Office Hadley Centre,
Exeter, U.K.

Citation: Rugenstein, M., M. Zelinka, K. B. Karnauskas, P. Ceppi, and T. Andrews (2023), Patterns of surface warming matter for climate sensitivity, Eos, 104,
https://doi.org/10.1029/2023EO230411. Published on 31 October 2023.

Text © 2023. The authors. CC BY-NC-ND 3.0

Except where otherwise noted, images are subject to copyright. Any reuse without express permission from the copyright owner is prohibited.
</item 2>

<item 3>
See stunning images of STEVE and auroras from this weekend's powerful solar storm (Live Science: The Most Interesting Articles, 2023-11-09T14:51:14+00:00)
5, according to spaceweather.com.

During a solar storm, energized particles from the sun slam into Earth's atmosphere at speeds of up to 45 million mph (72 million km/h) and our planet's
magnetic field funnels the particles toward the poles. The supercharging of molecules in Earth's atmosphere triggers the colorful spectacles, which usually
remain limited to areas at high latitudes for the aurora borealis (northern lights) and the aurora australis (southern lights).

Below, we take a look at some of the best aurora photos captured by skywatchers around the world.

Debby Thorne captured this beautiful display from Cullen on the Moray Firth in Scotland with an iPhone 14 Pro in night mode on Nov. 5.

Vibrant pink aurora display from Cullen on the Moray Firth in Scotland looking towards Bow Fiddle Rock.
</item 3>

<item 4>
'We know far more about the deep ocean than the moon or Mars,' says explorer Jon Copley (Live Science: The Most Interesting Articles, 2023-09-28T11:01:16+00:00)
The shorter format is an opportunity to focus and update the information — there have been quite a few discoveries in lots of different aspects of deep sea
biology since I wrote "Ask an Ocean Explorer."

We know far more about the deep ocean and its inhabitants than about the moon or Mars, says Jon Copley. (Image credit: Giordano Cipriani via Getty Images)

SP: Research has made great strides in recent years, I'm sure. What are some of the most exciting, new discoveries you discuss in the book?

JC: We're finding out a lot more about how deep sea animals interact with each other and their environment. An area where we've seen a lot of interesting papers
over the past five years has been in sensory ecology — realizing how animals perceive their environment, how they respond to that, how they avoid being seen by
predators... It was nice to bring some of those together in a couple of the chapters.
</item 4>

<item 5>
Patterns of Surface Warming Matter for Climate Sensitivity (Eos: Earth And Space Science News, 2023-10-31T12:03:09+00:00)
Gregory, J. M., et al. (2004), A new method for diagnosing radiative forcing and climate sensitivity, Geophys. Res. Lett., 31, L03205,
https://doi.org/10.1029/2003GL018747.

Gregory, J. M., et al. (2020), How accurately can the climate sensitivity to CO 2 be estimated from historical climate change?, Clim. Dyn., 54, 129–157,
https://doi.org/10.1007/s00382-019-04991-y.

Lin, Y., et al. (2021), The dominant contribution of Southern Ocean heat uptake to time-evolving radiative feedback in CESM, Geophys. Res. Lett., 48,
e2021GL093302, https://doi.org/10.1029/2021GL093302.

Rugenstein, M., et al.
</item 5>

<item 6>
'We know far more about the deep ocean than the moon or Mars,' says explorer Jon Copley (Live Science: The Most Interesting Articles, 2023-09-28T11:01:16+00:00)
SP: Some of the chapters focus on dispelling misconceptions people might have about what's down there in the ocean. What, to your mind, is the biggest, most
pervasive myth about the deep sea?

JC: It's the idea that we know almost nothing about it. There's this very popular idea that we know more about the moon or Mars than the deep ocean. That's only
really true for one very specific aspect of knowledge — having a detailed map of the terrain of its solid surface — because the moon and Mars are not covered in
seawater, which blocks radar and means we have to use sonar in the deep ocean. Apart from that, we know far more about the deep ocean than those other places.

SP: The deep sea has attracted a lot of attention recently in the advent of deep sea mining . How worried are you about that?
</item 6>

<item 7>
'We know far more about the deep ocean than the moon or Mars,' says explorer Jon Copley (Live Science: The Most Interesting Articles, 2023-09-28T11:01:16+00:00)
But I'm confident that we will see protection for active hydrothermal vents, because we scientists have been saying that for years.

Hydrothermal vents are some of the most vulnerable deep sea habitats and home to 400 animal species not found anywhere else. (Image credit: Universal History
Archive/Universal Images Group via Getty Images)

SP: Deep sea mining is perhaps more manageable in terms of its impacts than other human activities. If not mining, what is the biggest human threat to the deep
sea?

JC: To my mind, it's climate change . And it affects the deep ocean in lots of different ways. The one that concerns me particularly is deoxygenation — the
reduction in oxygen levels — because deep sea animals need oxygen and they get it from the seawater.

Oxygen is carried down by currents that form in the polar regions and sink and spread throughout the deep ocean. As a result of climate change, the ocean is
getting warmer and that means it can't carry as much dissolved oxygen .
</item 7>

<item 8>
10 scorching-hot discoveries made about the sun in 2023 (Live Science: The Most Interesting Articles, 2023-12-24T14:00:00+00:00)
However, researchers think that solar auroras are created by electrons that are accelerated to incredibly high speeds along the sun's magnetic field lines
instead.

Biggest-ever solar storm unearthed

A superpowered solar flare slammed into our planet 14,000 years ago, ancient tree rings show. (Image credit: Getty Images)

In October, researchers revealed that a superpowered solar storm, known as a Miyake Event, slammed into Earth around 14,000 years ago. And it could have been
the most powerful solar outburst to ever hit Earth , experts said.

Researchers found evidence of the cataclysmic event lurking within fossilized tree rings that were recently unearthed in the French Alps. The preserved plants
all had off-the-chart levels of radiation in the same rings, which showed they all soaked up the radiation at the same time — and only a powerful Miyake Event
could explain the levels of radiation the team found.

"A similar solar storm today would be catastrophic for our modern technological society," the researchers wrote.
</item 8>

<item 9>
'We know far more about the deep ocean than the moon or Mars,' says explorer Jon Copley (Live Science: The Most Interesting Articles, 2023-09-28T11:01:16+00:00)
The idea that chemosynthesis — where life is powered by a form of chemical energy instead of sunlight with photosynthesis — could sustain whole populations of
animal species was impossible, until we discovered hydrothermal vents and other, similar habitats.

Deep sea vents also glow very faintly — too faintly for the human eye to see, but bright enough that microbes can use it as an energy source. Again, it expands
our notion of what's possible in the cosmos, because you don't necessarily have to be that close to a bright star, potentially, to sustain life.

"Deep Sea: 10 Things You Should Know" is available in the U.K. to order on Amazon .

This interview has been condensed and lightly edited for length.

Deep sea creatures have evolved extreme strategies to cope with their environment. Read about the trials and tribulations of their sex lives in this excerpt
from "Deep Sea: 10 Things You Should Know."
</item 9>

<item 10>
Patterns of Surface Warming Matter for Climate Sensitivity (Eos: Earth And Space Science News, 2023-10-31T12:03:09+00:00)
Winton, M., K. Takahashi, and I. M. Held (2010), Importance of ocean heat uptake efficacy to transient climate change, J. Clim., 23, 2,333–2,344,
https://doi.org/10.1175/2009JCLI3139.1.

Wills, R. C. J., et al. (2022), Systematic climate model biases in the large-scale patterns of recent sea-surface temperature and sea-level pressure change,
Geophys. Res. Lett., 49, e2022GL100011, https://doi.org/10.1029/2022GL100011.

Zhou, C., et al. (2021), Greater committed warming after accounting for the pattern effect, Nat. Clim. Change, 11, 132–136,
https://doi.org/10.1038/s41558-020-00955-x.
</item 10>

<item 11>
How the conspiracy-fueled Epoch Times went mainstream and made millions (Hacker News, 2023-10-16T03:41:24+00:00)
(Unlike most major newspapers, The Epoch Times isn't audited by the two major independent collectors of circulation data.) The nonprofit has amassed a fortune,
growing its revenue by a staggering 685% in two years, to $122 million in 2021, according to the group’s most recent tax records.

Its editorial vision — fueled by a right-wing slant and conspiracy theories — is on display in recent reports on how “Jan. 6 Capitol Hill Security Footage
Challenges Key Narratives” and “Meteorologists, Scientists Explain Why There Is ‘No Climate Emergency.’” Its video series include a documentary-style film
alleging widespread vaccine injury and death and an exposé of an alleged world government agenda to harm farmers, cull the population and force survivors to eat
bugs.

What The Epoch Times lacks in standards, it makes up for in style and form, mirroring the aesthetics of journalism — a feature that’s attracted subscribers and
big-name supporters.

Anti-vaccine activist and presidential candidate Robert F. Kennedy Jr.
</item 11>

<item 12>
10 scorching-hot discoveries made about the sun in 2023 (Live Science: The Most Interesting Articles, 2023-12-24T14:00:00+00:00)
The sun is smaller than we realized

The sun may not be quite as big as we thought. (Image credit: EVE, and HMI science NASA/SDO and the AIA, teams)

The outer edge of the sun's atmosphere, or corona, does not extend out quite as far as we previously thought , a study published in November revealed.

Until recently, the best way to measure the sun's corona was to observe it during a solar eclipse when it becomes clearly visible around the moon. But new
technologies have allowed scientists to measure the oscillations, or waves, that travel through the corona. These waves do not travel quite as far as expected.

The difference between the new findings and previous estimates is relatively small: The sun is likely somewhere between 0.03% and 0.07% smaller than we thought.
However, scientists say this could make a big difference in how we study our star.
</item 12>

<item 13>
10 scorching-hot discoveries made about the sun in 2023 (Live Science: The Most Interesting Articles, 2023-12-24T14:00:00+00:00)
Researchers hypothesized that the sun's core may have a high concentration of dark matter and, if this is the case, they predict that it will occasionally emit
slightly more neutrinos than normal. However, these extra neutrinos have not been detected so far.

Ancient anomaly in sun's solar cycle

Ancient texts from Korea suggest the sun's solar cycle used to be much shorter. (Image credit: Yan et al. 2023)

It currently takes around 11 years for the sun to complete one solar cycle, during which it transitions from solar minimum to solar maximum and back again. But
a pre-print paper published in June suggests that past cycles may have been much shorter.

Researchers studied ancient texts unearthed in Korea, which contain detailed accounts of auroral displays during the Maunder Minimum — a period of reduced solar
activity between 1645 and 1715. They found that solar cycles during this time likely lasted only eight years .

However, scientists have not been able to properly explain why the solar cycle shortened during this period.
</item 13>

<item 14>
Patterns of Surface Warming Matter for Climate Sensitivity (Eos: Earth And Space Science News, 2023-10-31T12:03:09+00:00)
Feedbacks calculated from observations or from atmosphere-only model simulations forced with the observed surface warming pattern over the past couple of
decades imply less warming than those from model simulations with a fully interactive ocean, which have the freedom to create their own surface warming patterns
[e.g., Gregory et al., 2020].

The third strand of research came from oceanography, showing that the atmospheric cooling effect of ocean heat uptake differs depending on where it occurs: One
unit of ocean heat uptake in high latitudes cools Earth more effectively than the same unit taken up by the low-latitude oceans. This difference is relevant
because the largest heat uptake by the ocean occurs at higher latitudes. The effect, termed ocean heat uptake efficacy, turns out to be another manifestation of
the dependence of radiative feedbacks on surface temperature patterns [Winton et al., 2010; Lin et al., 2021].
</item 14>

<item 15>
'We know far more about the deep ocean than the moon or Mars,' says explorer Jon Copley (Live Science: The Most Interesting Articles, 2023-09-28T11:01:16+00:00)
We can go out at night and if we look at the sky, we might wonder about what's going on up there. But you can't glance into the deep sea in the same way, so it
has become a realm of myth and darkness. Even the names of the deepest bits of the deep sea — the abyssal plains and the hadal zone — evoke that kind of
underworld. It's nice to be able to shine a light on that for people and to highlight how our lives are connected to it.

The deep sea and the names we give some its features evoke "some kind of underworld," says Jon Copley. (Image credit: A. Martin UW Photography via Getty Images)

SP: Speaking of the sky, how does exploring the deep ocean inform the search for life outside our solar system ?

JC: Deep sea exploration has shown us that the range of conditions under which life can thrive is far greater than we imagined.
</item 15>

<item 16>
What about the Mediterranean lifestyle reduces mortality? Scientists find out (Advanced Science News, 2023-09-26T09:49:27+00:00)
The scientists found that adoption of the Mediterranean lifestyle was indeed feasible and could be adapted to local contexts, such as availability of
ingredients, their affordability, local culinary traditions, and food preferences. Participants were found to have lowered their risk of cancer and
cardiovascular disease relative to the general population.

“We found that the three blocks of the MEDLIFE were independently associated with lower […] mortality,” explained Sotos-Prieto. “And within block 3 [physical
activity, rest, social habits, and conviviality] we found that participating in collective sports, limiting sedentary activities, and having adequate hours of
sleep (6-8 hours) were associated with lower mortality.”

However, there were some variables that could not be taken into account due to a lack of information. This was the case for olive oil consumption, a prominent
component of the Mediterranean diet previously associated with protective roles in many chronic diseases. “It is probable that we are underestimating the
Mediterranean lifestyle association,” said Sotos-Prieto.

To nap or not to nap?
</item 16>

<item 17>
What about the Mediterranean lifestyle reduces mortality? Scientists find out (Advanced Science News, 2023-09-26T09:49:27+00:00)
However, the challenge lies in deciphering which elements of the Mediterranean lifestyle contribute most significantly to improved health. Sotos-Prieto and her
team designed and developed a Mediterranean lifestyle index called MEDLIFE using a questionnaire that calculated an individual’s adherence to a Mediterranean
way of life. This index considers three primary components: food consumption, dietary habits, and physical activity, including rest, social habits, and
conviviality.

This type of analysis allowed the researchers to dissect the impact of each of these components, even drilling down to specific items like “hours of sleep” or
“socializing with friends”. Moreover, the MEDLIFE index could help capture synergistic effects of multiple components that may not be apparent when examining
individual components in isolation.

In their study, the team evaluated the impact of a Mediterranean-like lifestyle over the course of ten years in more than 110,000 participants located in the
UK.
</item 17>

<item 18>
Patterns of Surface Warming Matter for Climate Sensitivity (Eos: Earth And Space Science News, 2023-10-31T12:03:09+00:00)
Acknowledgments

The authors thank all participants of the US CLIVAR pattern effect workshop. M.Z.’s work was supported by the U.S. Department of Energy (DOE) Regional and
Global Model Analysis program area and was performed under the auspices of DOE by Lawrence Livermore National Laboratory under contract DE-AC52-07NA27344. P.C.
was supported by the UK Natural Environment Research Council, grants NE/T006250/1 and NE/V012045/1. T.A. was supported by the Met Office Hadley Centre Climate
Programme funded by the Department of Business, Energy and Industrial Strategy and received funding from the European Union’s Horizon 2020 research and
innovation program under grant agreement 820829. M.R. was supported by NASA under grant 80NSSC21K1042.

References

Andrews, T., et al. (2022), On the effect of historical SST patterns on radiative feedback, J. Geophys. Res.
</item 18>

<item 19>
Patterns of Surface Warming Matter for Climate Sensitivity (Eos: Earth And Space Science News, 2023-10-31T12:03:09+00:00)
The most pressing question is whether climate model simulations will be as far off from observations in the future as they have been relative to recent past
conditions (compare Figure 2, left and right). If this turns out to be the case, how will model biases in surface warming trends be reflected in radiative
feedbacks and global mean warming rates? We need to quantify whether coupled models compensate for their bias in the surface warming pattern and radiative
feedbacks through erroneous ocean heat uptake rates or aerosol forcings.

The advent of global coupled storm- and cloud-resolving models, which currently can simulate only a few months to years at a time, presents an exciting
opportunity. How do we evaluate surface warming patterns and radiative feedbacks in these simulations and compare them meaningfully to observations and coarser
resolution models, knowing that even several decades are not enough to robustly detect a forced trend in some regions?
</item 19>

<item 20>
See stunning images of STEVE and auroras from this weekend's powerful solar storm (Live Science: The Most Interesting Articles, 2023-11-09T14:51:14+00:00)
"I had to try for a pano to fit it all in. This arc was right above my head at the time!" Hamil posted on X (formerly known as Twitter).

Brilliant aurora display last night at Glenarm - including my first sub auroral arc of solar cycle 25! I had to try for a pano to fit it all in. This arc was
right above my head at the time! pic.twitter.com/MLQOh8Lp14November 5, 2023 See more

But not all the light shows were auroras! During the peak of the storm, STEVE made an appearance for some!

STEVE is an aurora-like glow that often accompanies the northern lights, yet is a distinct phenomenon, according to the American Geophysical Union (AGU). The
acronym stands for Strong Thermal Emission Velocity Enhancement.
</item 20>

<item 21>
See stunning images of STEVE and auroras from this weekend's powerful solar storm (Live Science: The Most Interesting Articles, 2023-11-09T14:51:14+00:00)
Skywatchers worldwide were treated to a magnificent aurora light show over the weekend as northern lights were reported as far south as Greece and Turkey.

The colorful aurora displays were triggered by a strong geomagnetic storm that peaked as a strong G3 on Nov. 5 at 12:40 p.m. EST (1740 GMT) on the 5-grade scale
used by the U.S. National Oceanic and Atmospheric Administration (NOAA) to assess the severity of space weather events.

Geomagnetic storms are disturbances to Earth's magnetic field caused by solar material from coronal mass ejections (CME) — large expulsions of plasma and
magnetic fields from the sun's atmosphere. This particular geomagnetic storm was triggered by not one but two CMEs that slammed into Earth on Nov 4 and Nov. 5,
according to spaceweather.com.
</item 21>

<item 22>
10 scorching-hot discoveries made about the sun in 2023 (Live Science: The Most Interesting Articles, 2023-12-24T14:00:00+00:00)
In addition to being the largest and most powerful object in the solar system , the sun is also one of the most enigmatic entities in our cosmic neighborhood,
which makes it hard for researchers to pin down exactly how it works. We are constantly learning new things about our home star, and 2023 has been no different.
From learning more about the upcoming solar maximum to uncovering ancient superflares and mysterious heartbeat signals, here are the top 10 things we've learned
about the sun this year.

Solar maximum is right around the corner

During the solar maximum (left), the sun is much more chaotic than during the solar minimum (right). (Image credit: NASA/Solar Dynamics Observatory)

The major news about the sun from this year is that we are fast approaching the solar maximum and that it's going to be more explosive than we initially
thought.
</item 22>

<item 23>
Patterns of Surface Warming Matter for Climate Sensitivity (Eos: Earth And Space Science News, 2023-10-31T12:03:09+00:00)
Most important, models do not re-create observed cooling in the equatorial and subtropical eastern Pacific and Southern Ocean (Figure 2, right), and it is
concerning that all models have the same sign of error in the trend patterns [e.g., Wills et al., 2022]. In addition, models strongly disagree about the
timescales over which future warming may occur in these regions.

The advent of global coupled storm- and cloud-resolving models, which currently can simulate only a few months to years at a time, presents an exciting
opportunity.

Our limited knowledge of the drivers of surface warming pattern biases in climate models hampers our ability to evaluate these biases. We do not know whether
these models’ inability to reproduce observed trends is due to biases in how they represent the spectrum of internal variability, aerosol forcing,
ocean-atmosphere interactions, deep and shallow atmospheric convection, Southern Ocean cloud-radiative properties, ocean thermocline depth, and ocean
circulation or something else entirely.
</item 23>

<item 24>
10 scorching-hot discoveries made about the sun in 2023 (Live Science: The Most Interesting Articles, 2023-12-24T14:00:00+00:00)
"A similar solar storm today would be catastrophic for our modern technological society," the researchers wrote.

Ancient 'superflares' may have sparked life on Earth

Ancient "superflares" could have sparked life on Earth, researchers claim. (Image credit: NASA's Goddard Space Flight Center)

Continuing the ancient solar storm trend, a May study revealed that "superflares" from the early hyperactive sun could have provided the energy needed to spark
life on Earth billions of years ago.

Researchers recreated Earth's early atmosphere in the lab and fired charged particles, like those found in solar wind, at the primitive gasses and found that
this created both amino acids and carboxylic acids — building blocks for proteins and all organic life.

Similar experiments recreating lightning have also created these compounds in the lab. But the team argues that lightning strikes would not have provided
anywhere near as much power as superflares, which makes them a less suitable candidate for kickstarting life on Earth.
</item 24>

<item 25>
Patterns of Surface Warming Matter for Climate Sensitivity (Eos: Earth And Space Science News, 2023-10-31T12:03:09+00:00)
Res. Atmos., 127, e2022JD036675, https://doi.org/10.1029/2022JD036675.

Bloch-Johnson, J., et al. (2021), Climate sensitivity increases under higher CO 2 levels due to feedback temperature dependence, Geophys. Res. Lett., 48,
e2020GL089074, https://doi.org/10.1029/2020GL089074.

Forster, P., et al. (2021), The Earth’s energy budget, climate feedbacks, and climate sensitivity, in Climate Change 2021: The Physical Science Basis. Working
Group I Contribution to the Sixth Assessment Report of the Intergovernmental Panel on Climate Change, edited by V. Masson-Delmotte et al., pp. 923–1,054,
Cambridge Univ. Press, New York, https://doi.org/10.1017/9781009157896.009.
</item 25>

<item 26>
10 scorching-hot discoveries made about the sun in 2023 (Live Science: The Most Interesting Articles, 2023-12-24T14:00:00+00:00)
Back when the current solar cycle began in 2019, forecasts from space weather scientists suggested that the solar maximum would arrive sometime from 2025 onward
and be relatively weak compared to past solar cycles. However, numerous warning signs early in the year, including rising sunspot numbers , powerful X-class
solar flares and changes in Earth's upper atmosphere , hinted that the solar cycle was not progressing as expected.

In June, Live Science published an exclusive, in-depth feature on the upcoming solar maximum, which revealed that the explosive peak would likely arrive by 2024
and be more active than the initial forecast suggested. And in October, space weather scientists released an updated forecast for the current solar cycle, which
is more in line with what experts told Live Science.

When solar maximum does arrive, we can expect to be bombarded with more solar storms, which will result in frequent auroral displays , radio blackouts,
potential satellite problems and disruptions to the migration patterns of some animals .
</item 26>

<item 27>
Patterns of Surface Warming Matter for Climate Sensitivity (Eos: Earth And Space Science News, 2023-10-31T12:03:09+00:00)
In other words, first, we need to improve our understanding of drivers of sea surface temperature patterns—decadal coupled variability; the pace and spatial
structure of ocean heat uptake; and forcing by aerosols, greenhouse gases, and volcanoes—as well as the relative timing of these drivers. An important goal is
to explain historical patterns quantitatively and to predict their likely future evolution. Second, we need to quantify the dependence of local and remote
top-of-the-atmosphere radiative fluxes on the magnitude, spatial scale, and sign (positive or negative) of surface temperature changes. Third, we have to
explain how ocean heat uptake and radiative feedback are connected on various timescales, both globally and regionally.

Interpreting Paleorecords Requires Caution

In the same way that the historical evolution of surface warming and the planet’s radiation budget inform Earth’s future only to a limited extent, analyses of
paleorecords for recent and deep time intervals must account for the pattern effect to be applicable to climate projections of the future.
</item 27>

<item 28>
Patterns of Surface Warming Matter for Climate Sensitivity (Eos: Earth And Space Science News, 2023-10-31T12:03:09+00:00)
The three strands of research have converged over the past few years, highlighting that understanding the pattern effect benefits from—and perhaps
requires—contributions from virtually all climate research communities studying large-scale ocean-atmosphere coupling and the dynamics that set regional to
global responses to external forcing.

To foster this work across communities, 140 scientists from around the world and from different disciplines gathered for a US CLIVAR (U.S. Climate Variability
and Predictability Program) workshop in May 2022 in Boulder, Colo. Below, we present the current consensus that emerged during the workshop and raise questions
that require urgent attention from scientists.

The Past Is a Poor Analogue for the Future

Research on the pattern effect has exposed limitations of using equilibrium climate sensitivity to constrain future warming and, conversely, of using recently
observed warming to constrain equilibrium climate sensitivity. The foremost implication of the pattern effect is that historically observed climate change does
not constrain the upper limit of climate sensitivity [Sherwood et al., 2020; Forster et al., 2021].
</item 28>

<item 29>
2023’s solar discoveries included: an earlier, stronger-than-expected solar maximum; a corona slightly smaller than estimated; aurora-like radio emissions above
sunspots; evidence in tree rings of a potentially record-breaking storm 14,000 years ago; experiments suggesting ancient superflares could have helped form
life’s chemical building blocks; a speculative dark-matter-neutrino link; evidence of eight-year solar cycles during the Maunder Minimum; an explanation for
flare “heartbeat” signals; dense
</item 29>

<item 30>
Patterns of Surface Warming Matter for Climate Sensitivity (Eos: Earth And Space Science News, 2023-10-31T12:03:09+00:00)
However, they also depend on the spatial pattern of surface warming: Much like applying a force uniformly over someone’s entire body will elicit a very
different reaction than tickling the soles of that person’s feet, a degree of global warming spread out evenly will cause a different radiative response than if
that same warming were concentrated in a climate sweet spot (a location where surface warming produces efficient radiative damping).

A wide variety of processes affect the evolution of surface temperature, from greenhouse gas forcing and regional aerosol forcing to natural oscillations
involving the ocean and atmosphere to the continental boundary conditions and the extent of ice sheets and sea ice. The pattern of surface temperature change
over the past 40 or so years featured a pronounced spatial structure, with some locations even cooling in spite of the global mean warming on the order of 1 K
(Figure 2, bottom left).

Fig. 2. At left is the surface and vertical structure of warming observed over the past few decades in the tropical Pacific.
</item 30>

<item 31>
Patterns of Surface Warming Matter for Climate Sensitivity (Eos: Earth And Space Science News, 2023-10-31T12:03:09+00:00)
Strong warming in regions of deep convection such as the western Pacific is communicated throughout the troposphere and leads to strong warming aloft, enhancing
radiative emission to space. In contrast, parts of the eastern Pacific have cooled. Warming aloft and cooling at the surface enhance the lower tropospheric
inversion strengths in the eastern Pacific and promote extensive shallow cloud cover that reflects solar radiation and keeps Earth relatively cool. At right is
a typical representation of climate change simulated with coupled climate models, which create their own surface warming pattern that differs from the observed
one. In coupled model simulations, warming aloft is less pronounced, and relative to the observed case, the lower tropospheric inversion strength is decreased,
and cloud cover is reduced through time. Both factors lead to less efficient cooling near Earth’s surface in models than in nature.

Feedbacks involving clouds and the atmospheric temperature structure are most sensitive to spatial differences in warming.
</item 31>

<item 32>
Patterns of Surface Warming Matter for Climate Sensitivity (Eos: Earth And Space Science News, 2023-10-31T12:03:09+00:00)
The reason for the poor predictive power of the climate record from past decades is that the observed surface warming pattern caused feedbacks that were more
stabilizing than the ones projected for the future. The warming was particularly pronounced in the sweet spots of the western Pacific and the subtropical
eastern Pacific—a perfect combination for enhanced radiative damping (Figure 2, left). In particular, low-lying cumulus clouds in the eastern Pacific covered a
larger area and reflected more sunlight back to space than studies suggest they will in the future.

Difficulty in quantifying the pattern effect stems from uncertainties in observed surface temperature trends, the magnitude of ocean heat uptake, and the short
observational record of Earth’s energy budget.

Importantly, the measurement and magnitude of the observed pattern effect are still debated and uncertain.
</item 32>

<item 33>
10 scorching-hot discoveries made about the sun in 2023 (Live Science: The Most Interesting Articles, 2023-12-24T14:00:00+00:00)
However, scientists have not been able to properly explain why the solar cycle shortened during this period.

Mysterious 'heartbeat' puzzle solved

Scientists finally got to the bottom of what was causing mysterious heartbeat-like signals coming from solar flares. (Image credit: National Centre for Radio
Astrophysics)

For more than a decade, scientists have pondered the origins of mysterious heartbeat-like patterns within streams of electromagnetic radiation that shoot out of
the sun during solar flares.

The streams of radiation, known as solar radio bursts, normally flow non-stop out of the sun. But sometimes, there are fluctuations or gaps in the stream, known
as quasi-periodic pulsations, which when viewed on a graph look similar to an electrocardiogram (ECG or EKG) of a human heart.

Earlier this year, scientists studied some of these mysterious patterns produced during a 2017 solar flare. They found that the patterns were created by
fluctuations within invisible fields of electrical current that run across loops of plasma on the solar surface.
</item 33>

<item 34>
See stunning images of STEVE and auroras from this weekend's powerful solar storm (Live Science: The Most Interesting Articles, 2023-11-09T14:51:14+00:00)
Red and green aurora above Penmon Lighthouse, Anglesey. (Image credit: Gareth Mon Jones)

"A whopper of a display on Anglesey tonight," Jones wrote on X. "my girlfriend was happy to see one of the best displays of the northern lights in a long time"

Philip McErlean witnessed the aurora borealis shine above the southern shores of Lough Neagh, Northern Ireland.

Pink and green lights above Lough Neagh, Northern Ireland. (Image credit: Philip McErlean)

"It was an exceptional night of aurora here in Northern Ireland and one of the best displays I have seen/photographed." McErlean told Space.com

Many skywatchers also took to X (formerly known as Twitter) to share their aurora encounters.

Space weather physicist Tamitha Skov was at a loss for words as she retweeted photographs of bright red auroras seen over Greece.

"Even though this #solarstorm peaked at a G3, such a view is indeed special.
</item 34>

<item 35>
Patterns of Surface Warming Matter for Climate Sensitivity (Eos: Earth And Space Science News, 2023-10-31T12:03:09+00:00)
And most pressing for the communities relying on the coupled models’ climate change projections, To what extent are the remaining carbon budgets [Zhou et al.,
2021] with respect to global warming targets, rates of near-term future warming, and detection and attribution efforts contingent on the pattern effect?

A Collaborative Outlook

Working to solve the problems outlined above at the intersection of different disciplines and with input from different research communities will likely benefit
related research into, for example, the sensitivity of tropical cyclones and future rainfall changes in the southwestern United States or in South America to
surface warming patterns.

Promising new tools and observations are beginning to emerge. They include targeted model experiments and intercomparisons, extended global satellite
observations of clouds and radiation, Argo floats sampling deep-ocean heat uptake, estimates of radiative imbalances before the year 2000, and new observational
constraints on clouds’ sensitivity to environmental controlling factors. These developments encourage an optimistic outlook on our ability to quantify the
pattern effect and its implications over the next couple of years.
</item 35>

<item 36>
See stunning images of STEVE and auroras from this weekend's powerful solar storm (Live Science: The Most Interesting Articles, 2023-11-09T14:51:14+00:00)
Wonder if the changing magnetic field of Earth and growing equatorial #auroral shows are playing a role here?" Skov wrote.

At a loss for words: #Aurora is gracing the skies over Greece. Even though this #solarstorm peaked at a G3, such a view is indeed special. Wonder if the
changing magnetic field of Earth and growing equatorial #auroral shows are playing a role here? https://t.co/eRA9wwlcEhNovember 6, 2023 See more

Auroras were even reported in Turkey.
</item 36>

<item 37>
A scientist reckons with climate grief (Yahoo News, 2023-12-24T13:06:02+00:00)
He is fixated on them.

Kalmus, 49, thinks civilization is on the path to break down, the Biden administration is clueless on climate, and that he might get fired from his job at NASA
if he is arrested for a third time protesting what he views as downright madness: the continued use of fossil fuels.

Kalmus visited the seaside town of Belfast, Maine, in July and August to visit the Possibility Alliance homestead as he looked for inspiration on how to best
live with the effects climate change. (Evan Bush / NBC News)

“It’s kind of weird and lonely,” he said. “People don’t want to talk about this stuff at parties.”

Kalmus, whose strident tweets reach some 340,000 followers on X, is at the vanguard of a group of scientists who are increasingly disillusioned and growing
convinced that more radical action is needed to wake up political leaders.
</item 37>

<item 38>
'We know far more about the deep ocean than the moon or Mars,' says explorer Jon Copley (Live Science: The Most Interesting Articles, 2023-09-28T11:01:16+00:00)
When water is warmer, the metabolism of things living in the water runs faster and they use up oxygen more quickly, so that makes the problem even worse. And
thirdly, we know that the currents carrying oxygen down to the deep ocean are weakening , because melting ice sheets are making the water fresher and blocking
the formation of dense water than sinks.

Those currents take centuries to complete their journey, which means the changes we have already made are going to carry on being felt for centuries. The deep
ocean is already on track to have 10% less oxygen overall globally than it did in preindustrial times by 2400. It's hard to predict what the knock-on effects
are going to be, but they are going to be widespread and they are coming.

SP: You dedicate much of your time to communicating deep sea science with lay audiences. Why is that so important to you?

JC: I enjoy talking to people about the deep sea because it's not somewhere we think about every day.
</item 38>

<item 39>
'We know far more about the deep ocean than the moon or Mars,' says explorer Jon Copley (Live Science: The Most Interesting Articles, 2023-09-28T11:01:16+00:00)
How worried are you about that?

JC: I think it's great that deep sea mining has made people care more about the deep ocean, but it hasn't actually started yet and research does not support
some of the more hyperbolic headlines.

Related: More than 5,000 new species found in 'pristine' deep-sea wilderness. But they could soon be wiped out.

There's a lot of research focused on how we're going to manage mining, if it does go ahead. And there are some habitat types in the deep ocean that we don't
need to do further research on, because we know they are so vulnerable. We know that we would risk species extinction at active hydrothermal vents, for example,
because they're a tiny habitat globally — just 50 square kilometers [19 square miles] — with more than 400 animal species not found in any other habitat type.
</item 39>

<item 40>
10 scorching-hot discoveries made about the sun in 2023 (Live Science: The Most Interesting Articles, 2023-12-24T14:00:00+00:00)
However, much more work is needed before any concrete conclusions can be made.

'Ghost particles' could reveal hidden dark matter

Neutrinos spat out by the sun could lead us to a hidden treasure trove of dark matter. (Image credit: Artistic rendering by Christopher Dessert, Nicholas L.
Rodd, Benjamin R. Safdi, Zosia Rostomian (Berkeley Lab), based on data from the Fermi Large Area Telescope.)

The sun may be harboring hidden particles of dark matter in its fiery guts and neutrinos , or "ghost particles" that are spat out by the sun, could be the key
to finding them , a pre-print paper published in August suggested.

Dark matter is an elusive type of matter whose identity is still a mystery to scientists. Dark matter rarely interacts with regular matter or light but when it
does it is theorized to emit neutrinos, which have almost no mass and no electrical charge.
</item 40>

<item 41>
Patterns of Surface Warming Matter for Climate Sensitivity (Eos: Earth And Space Science News, 2023-10-31T12:03:09+00:00)
Early in the 2010s, a substantial discrepancy was noted between estimates of climate sensitivity derived from climate models and estimates based on the observed
warming record and radiative balance, the balance between incoming and reflected solar radiation and outgoing terrestrial radiation. Estimates based on observed
warming pointed to much lower values than those derived from models. A key breakthrough toward solving this conundrum has been the recognition of the pattern
effect, the process whereby climate sensitivity depends on the geographic pattern of surface warming. This advance was rated as one of the most promising
avenues for further constraining climate sensitivity in the future [Forster et al., 2021].

Forcing, Feedbacks, and Climate Sweet Spots

Adding greenhouse gases to Earth’s atmosphere leads to a global energy surplus (less terrestrial radiation escapes to space), referred to as forcing. To restore
the energy balance, the planet must warm.
</item 41>

<item 42>
Northern Lights: Here are the best tips to help you spot the stunning display in the US and abroad (FOX News - Lifestyle, 2023-10-08T08:30:36+00:00)
This winter, head north and bring your warm hat and mittens with you as you watch the stunning Northern Lights, or Aurora Borealis, vividly light up the sky.

The display is expected to be even stronger and brighter than it has been in the past because of the sun's recent activity.

"Recent observations of sunspots, a measure of how active the sun is, show a dramatic increase from this time last year, and we are approaching the expected
peak of the 11-year solar cycle in 2024 or 2025," New Scientist reported.

NORTHERN LIGHTS DAZZLE IN OVER HALF-DOZEN STATES: NEW YORK, MINNESOTA, ARKANSAS

"This means that over the next few months in the Northern Hemisphere, the Northern Lights will probably be stronger than they have been for at least a decade."
</item 42>

<item 43>
Ocean explorer Jon Copley says we know more about deep-sea life than about the Moon or Mars; the comparison only holds for detailed surface maps. His book *Deep
Sea: 10 Things You Should Know* updates discoveries, including how animals sense and evade one another. Mining has not begun, but active hydrothermal vents—only
about 50 km² globally and home to 400-plus unique species—are especially vulnerable. Copley considers climate change the greater threat: warming, faster oxygen
</item 43>

<item 44>
Solar-cycle activity has produced stronger, widespread auroras, including a November G3 storm visible as far south as Greece and Turkey; dark, clear skies and
geomagnetic forecasts improve viewing chances. Research highlights uncertainty in climate sensitivity because regional warming patterns alter feedbacks. Solar
discoveries span unusual cycles, ancient storms, and flare behavior. Deep-sea life remains poorly mapped; climate change threatens vulnerable vent ecosystems,
alongside potential mining impacts.
</item 44>

<item 45>
10 scorching-hot discoveries made about the sun in 2023 (Live Science: The Most Interesting Articles, 2023-12-24T14:00:00+00:00)
However, scientists say this could make a big difference in how we study our star.

The sun has auroras too

Researchers have found that the sun can produce aurora-like phenomenon above sunspots. (Image credit: Sijie Yu)

Within the solar system, auroras were previously thought to only occur on some planets and moons. But a study from November revealed that the sun also has
auroras (although they are a little different from the ones we see on Earth).

Astronomers detected radio bursts crackling above a sunspot after pointing a radio telescope at the dark patch. The frequencies of the radio waves were very
similar to the wavelengths given off by auroras on Earth , which strongly suggests a similar process is occurring on the sun.

On Earth, auroras are born when solar storms and solar wind bash into our planet and temporarily weaken our magnetic shield, which allows radiation from the sun
to excite gas molecules in the upper atmosphere.
</item 45>

<item 46>
10 scorching-hot discoveries made about the sun in 2023 (Live Science: The Most Interesting Articles, 2023-12-24T14:00:00+00:00)
The European Space Agency's Solar Orbiter spotted tiny jets of plasma, known as picojets, shooting from tiny dark spots on the sun, known as coronal holes. The
mini jets are smaller than other solar jets but still pack a punch, and researchers think that they provide the necessary energy to trigger gusts of solar wind
.
</item 46>

<item 47>
Patterns of Surface Warming Matter for Climate Sensitivity (Eos: Earth And Space Science News, 2023-10-31T12:03:09+00:00)
In addition to our growing knowledge of the pattern effect, we also have learned that radiative feedbacks depend on global mean temperature itself: Warming
Earth by 1 K from the LGM emphasizes different feedbacks (e.g., the sea ice albedo feedback) than warming by 1 K from a Miocene hothouse world or warming from 4
to 5 K in a high-emission scenario in a century or two from today (e.g., the water vapor feedback [Bloch-Johnson et al., 2021]). The pattern effect and the
feedback temperature dependence add uncertainties to estimates of climate sensitivity based on the paleorecord, but quantifying their effects would make these
records more relevant to constraining climate sensitivity and expected future warming.

Outstanding questions concern how representative pattern changes in the past century, the past millennium, or quasi-equilibrated times millions of years ago are
of expected future changes.
</item 47>

<item 48>
10 scorching-hot discoveries made about the sun in 2023 (Live Science: The Most Interesting Articles, 2023-12-24T14:00:00+00:00)
The sun has shooting stars

Previously unknown blobs of plasma are raining down through the sun's corona. (Image credit: Patrick Antolin. Background image: ESA/Solar Orbiter EUI/HRI)

In July, scientists announced the discovery of a new feature in the sun's corona — shooting stars .

These "stars" are clumps of plasma that fall through the sun's upper atmosphere, like meteors falling to Earth, because they are cooler than the surrounding
plasma and, therefore, denser.

These dense plasma balls can reach up to 435 miles (700 kilometers) across and seem to fall along magnetic field lines created on the sun's surface. Scientists
dubbed this phenomenon coronal rain.

Mini solar wind 'jets' discovered

Solar wind is constantly streaming out of the sun. (Image credit: NASA/GSFC)

In August, scientists got a step closer to finally uncovering the origin of large outflows of solar particles, known as solar wind, that shoot out of the sun's
corona.
</item 48>

<item 49>
What about the Mediterranean lifestyle reduces mortality? Scientists find out (Advanced Science News, 2023-09-26T09:49:27+00:00)
DOI: 10.1016/j.mayocp.2023.05.031

Feature image credit: Brooke Lark on Unsplash
</item 49>

<item 50>
'We know far more about the deep ocean than the moon or Mars,' says explorer Jon Copley (Live Science: The Most Interesting Articles, 2023-09-28T11:01:16+00:00)
In a video interview with Live Science, Copley described the latest discoveries and where deep sea research is heading in a warming world.

Sascha Pare: Four years ago, when I was a student sitting in your deep sea ecology lectures, you had just published your first book, "Ask an Ocean Explorer"
(Hodder & Stoughton, 2019). That book had 25 chapters, each answering a question that people commonly ask you as a deep sea biologist. What did you set out to
do in "Deep Sea: 10 Things You Should Know"?

Related: Bizarre, alien-like creature discovered deep in Atlantic Ocean has 20 gangly arms

Jon Copley: This new book answers the top 10 questions that I know people have about the deep sea and also tackles some of the myths and popular misconceptions
that we sometimes hear.
</item 50>
=== END ITEM id=1f43185ea3214840 ===

=== ITEM id=cc74c6db00525376 ===
Gold sentences and facts:
Sentence 0: Even if he does, he's not a recommended play against the Ravens' top-10 TE defense.
  Fact 0.0: A player mentioned here is not a recommended play against the Ravens' top-10 TE defense.
  Fact 0.1: The player is not a recommended play even if that player plays.
Sentence 1: Matthew Stafford (@ Ravens), Geno Smith (@ 49ers), and Josh Dobbs (@ Raiders) are all risky against some of the league's better pass defenses.
  Fact 1.0: Matthew Stafford plays against the Ravens.
  Fact 1.1: Matthew Stafford is risky against some of the league's better pass defenses.
  Fact 1.2: Geno Smith plays against the 49ers.
  Fact 1.3: Geno Smith is risky against some of the league's better pass defenses.
  Fact 1.4: Josh Dobbs plays against the Raiders.
  Fact 1.5: Josh Dobbs is risky against some of the league's better pass defenses.

Retrieved items:
<item 1>
FanDuel Picks Week 15: Best NFL DFS lineup advice for daily fantasy football tournaments (Sporting News, 2023-12-13T20:28:00+00:00)
MORE SUPERDRAFT DFS: How to play SuperDraft

QB: Matthew Stafford, Rams (Multiplier 1.3x)

RB: Rachaad White, Buccaneers (Multiplier 1.2x)

RB: Bijan Robinson, Falcons (Multiplier 1.25x)

WR: Puka Nacua, Rams (Multiplier 1.25x)

WR: Deebo Samuel, 49ers (Multiplier 1.2x)

WR: Rashee Rice, Chiefs (Multiplier 1.35x)

TE: Tyler Conklin, Jets (Multiplier 1.7x)

FLEX: RB Derrick Henry, Titans (Multiplier 1.2x)

Our SuperDraft lineup aims to keep our Rams stack together with Stafford and Nacua while adding in other players with high floors and ceilings like White,
Samuel, and Henry. Considering the matchups, we like taking shots on Robinson, Rice, and Conklin, especially with the multipliers working overtime to bring in
an even better score.
</item 1>

<item 2>
Fantasy Football Week 13 Lineup Decisions: Starts, Sits, Sleepers, Busts to know for every game (CBSSports.com, 2023-11-30T22:10:58+00:00)
In their past three games, they gave up 4.1 yards per rush to the Ravens (just 6.3% of their runs went 10-plus yards), 7.8 yards per rush to the Steelers thanks
to a long TD run by Jaylen Warren (23.8% of their runs went 10-plus yards) and 4.6 yards per rush to the Broncos (18.5% of their runs went 10-plus yards).
Playing more snaps because the Browns offense has been inept isn't the reason for it either because they struggled with the run in the first half against all
three teams (over 5.3 yards per carry allowed against each). It's silly to say the Rams passing game is struggling when Matthew Stafford just threw four
touchdowns, but Cooper Kupp looked like he played hurt last week and Puka Nacua didn't look that much better.
</item 2>

<item 3>
NFL Fantasy Football Week 6 Lineup Decisions: Starts, Sits, Sleepers, Busts to know for every game (CBSSports.com, 2023-10-12T21:23:16+00:00)
BUCCANEERS: Only one quarterback, Jalen Hurts, has posted over 20 Fantasy points this season on the Bucs. And only one quarterback, Kirk Cousins (on 44
attempts) threw two touchdowns against them.

If the game were in Detroit I wouldn't hesitate to call Goff a must-start. But the Buccaneers defense deserves some credit for holding up against their
opponents. Plus, Goff's two big games came against bad secondaries and suspect pass rushes. This one is a little tougher. I think Goff is good enough to start
ahead of Trevor Lawrence, Sam Howell and Geno Smith, but I would put Matthew Stafford and Brock Purdy ahead of him.

Start 'em 10.0-7.00 6.99 - 5.01 5.00 - 0 Sit 'em

Flex Starter (Lineup Decisions) Projections powered by Sportsline Garrett Wilson WR NYJ N.Y.
</item 3>

<item 4>
Fantasy Football Week 13 Lineup Decisions: Starts, Sits, Sleepers, Busts to know for every game (CBSSports.com, 2023-11-30T22:10:58+00:00)
0-7.00 6.99 - 5.01 5.00 - 0 Sit 'em

The Lions need an answer for their ugly pass defense -- since their Week 9 bye they've been mostly great against the run (3.1 yards per carry allowed, one RB to
get 15-plus PPR points) but they rank bottom-six in completion rate allowed (68.4%), yards per attempt allowed (8.0), passing ADOT against (8.84 yards) and
defensive Expected Points Added (EPA) per dropback (-0.40, which is league-worst). And of their second-most eight passing touchdowns given up in three games,
five have come on passes of 15-plus Air Yards, which is tied for most in the league. They should catch a break with field stretcher Rashid Shaheed (thigh)
missing the matchup for New Orleans; Chris Olave looks like he will play.
</item 4>

<item 5>
Fantasy Football QB Rankings Week 14: Who to start, best sleepers at quarterback (Sporting News, 2023-12-07T22:06:00+00:00)
Matthew Stafford (@ Ravens), Geno Smith (@ 49ers), and Josh Dobbs (@ Raiders) are all risky against some of the league's better pass defenses. Stafford faces a
sound Ravens stop unit that entered their Week 13 bye allowing the second-fewest FPPG to QBs.

There's a chance the Vikings opt to start fellow QB Nick Mullens over Dobbs after his debacle last Monday night against the Bears, but if Minnesota elects to
stick with Dobbs, his rocky Week 12 outing concerns us against a Raiders defense that's been one of the more efficient pass defenses since Week 5, sitting
eighth in dropback EPA.

On the other hand, after an elite Week 13 effort in Seattle's one-possession loss to Dallas, fantasy owners might go looking to chase points with Smith, but
replicating last week's showing against the 49ers is a completely different ask for a QB who's underwhelmed this season.
</item 5>

<item 6>
Fantasy Football Week 13 Lineup Decisions: Starts, Sits, Sleepers, Busts to know for every game (CBSSports.com, 2023-11-30T22:10:58+00:00)
I'd expect that to be out the window now -- Flacco wasn't shy about chucking the rock deep with the Jets, attempting passes of 15-plus Air Yards on 20 percent
of his throws, and he had no problem focusing on one primary receiver (Garrett Wilson had 8, 14 and 11 targets in Flacco's starts). The hope is that both Flacco
and Cooper are experienced and capable enough to develop rhythm to salvage the Browns passing game. It's the only thing to buy into here as the Rams have
allowed the 12th fewest Fantasy points to wide receivers on the season and happen to have done well against deep throws against wide receivers (40% completion
rate allowed, two touchdowns, both top six on the season). Cooper's volume should hopefully push him to a decent Fantasy stat line. I'd give him a whirl over
Terry McLaurin, Marquise Brown and Diontae Johnson.
</item 6>

<item 7>
NFL Fantasy Football Week 6 Lineup Decisions: Starts, Sits, Sleepers, Busts to know for every game (CBSSports.com, 2023-10-12T21:23:16+00:00)
But the Buccaneers defense deserves some credit for holding up against their opponents. Plus, Goff's two big games came against bad secondaries and suspect pass
rushes. This one is a little tougher. I think Goff is good enough to start ahead of Trevor Lawrence, Sam Howell and Geno Smith, but I would put Matthew Stafford
and Brock Purdy ahead of him.

LAST WEEK: Even without two of his most explosive targets, Goff exploited the Panthers defense for 236 yards and four total touchdowns on 28 pass attempts. And
in the one specific area where you might have thought David Montgomery would have gotten the ball -- inside the 5 -- Goff threw two of his scores and dove for
another.

BUCCANEERS: Have been zone-heavy in three games but went man-to-man in an attempt to get back into their game against the Eagles in Week 3 and couldn't help
their cause. That's their only loss on the season.
</item 7>

<item 8>
FanDuel Picks Week 15: Best NFL DFS lineup advice for daily fantasy football tournaments (Sporting News, 2023-12-13T20:28:00+00:00)
WEEK 15 FANTASY ADVICE:

Sleepers | Busts | Projections | Start-sit

FanDuel Picks Week 15: NFL DFS lineup for GPP tournaments

Sunday main slate, $60,000 budget

QB Matthew Stafford, Rams vs. Commanders ($7,200). Stafford returns to the friendly confines of SoFi Stadium after having to deal with the elements in Baltimore
last week. After nearly pulling off the upset over the Ravens, the QB has a nice landing spot against a defense that is equivalent to the props used in training
camp. Washington can't slow anyone down, and it has only gotten worse since they traded away two of their best defenders at the deadline. Stafford doesn't have
the rushing upside, but he's more than capable of having a good day with his arm.

RB Rachaad White, Buccaneers @ Packers ($7,600). White stockholders are feeling pretty good right now after singing his praises all offseason.
</item 8>

<item 9>
Fantasy Football TE PPR Rankings Week 14: Who to start, best sleepers at tight end (Sporting News, 2023-12-07T22:14:00+00:00)
Packers) always has a high ceiling as the Giants' de facto No. 1 receiver.

Tyler Higbee (neck) was banged up last week, and he's no sure thing to suit up this week against Baltimore. Even if he does, he's not a recommended play against
the Ravens' top-10 TE defense.

We'll be updating these TE PPR rankings throughout the week, so check back for the latest player movement and analysis.

Fantasy TE PPR Rankings Week 14: Who to start, sit at tight end

Rankings based on full-point PPR formats

Rank Player

1 Travis Kelce, Chiefs vs. Bills

2 T.J. Hockenson, Vikings @ Raiders

3 Sam LaPorta, Lions @ Bears

4 David Njoku, Browns vs. Jaguars

5 Dalton Kincaid, Bills @ Chiefs

6 George Kittle, 49ers vs. Seahawks

7 Isaiah Likely, Ravens vs.
</item 9>

<item 10>
NFL Fantasy Football Week 6 Lineup Decisions: Starts, Sits, Sleepers, Busts to know for every game (CBSSports.com, 2023-10-12T21:23:16+00:00)
Weekly Breakdown MATCHUP vs WAS ATL -2.5 O/U 42.5 OPP VS TE 10th PROJ PTS 10.3 TE RNK 9th YTD Stats REC 18 TAR 32 REYDS 208 TD 0 FPTS/G 7.8 If last week had
been Week 1 then I would have been encouraged by Pitts' performance and would probably keep expectations high. But we've seen four really measly weeks from
Pitts before Week 5, so forgive me for not rushing back to him as a must-start tight end. The truth is that the matchup is a little tougher for him and for
Ridder, plus teams have beaten the Commanders on deep shots to wide receivers, not lumbering tight ends, so I'm not convinced Pitts will maintain his target
share or develop more explosive plays.
</item 10>
=== END ITEM id=cc74c6db00525376 ===
