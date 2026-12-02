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

This file has 1 items.

=== ITEM id=dccebda1e2352781 ===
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
How the conspiracy-fueled Epoch Times went mainstream and made millions (Hacker News, 2023-10-16T03:41:24+00:00)
In the runup to the 2020 election, a small news organization saw an opportunity.

The Epoch Times directed millions of dollars in advertising toward supporting President Donald Trump’s campaign and published dozens of articles parroting his
lies about the election — resulting in huge growth to its audience and its coffers.

The strategy garnered criticism from fact-checking groups and got it banned from advertising on Facebook, but it ultimately paid off — putting the once-fringe
newspaper on a path that perhaps only its leader, who claims to have supernatural powers, could have foreseen.

Today, The Epoch Times is one of the country’s most successful and influential conservative news organizations. It’s powered by Falun Gong, a religious group
persecuted in China, which launched The Epoch Times as a free propaganda newsletter more than two decades ago to oppose the Chinese Communist Party.

Funded through aggressive online and real-world marketing campaigns and big-money conservative donors, The Epoch Times now boasts to be the country’s
fourth-largest newspaper by subscriber count.
</item 1>

<item 2>
What about the Mediterranean lifestyle reduces mortality? Scientists find out (Advanced Science News, 2023-09-26T09:49:27+00:00)
To nap or not to nap?

The siesta, a brief afternoon nap, is a traditional habit in Mediterranean countries. But scientists are undecided as to whether it is a healthy practice.

In the current study, specific napping habits were found to be associated with higher risk of mortality and cardiovascular disease. However, and similar to the
case of olive oil consumption, the researchers say they did not have detailed information on frequency and duration of naps or sleep structure, such as how
often and for how long, which they say weakens their conclusion.

“Moreover, reverse causation is also possible, with people napping because of subclinical conditions or other chronic diseases (for instance, if they had more
prevalence of sleep apnea), especially since napping faces a stigma in Anglo-Saxon countries,” said Sotos-Preito.

”Previous studies have found a J-shaped relationship — a smile-like curve — between napping and cardiovascular diseases,” said Sotos-Prieto.
</item 2>

<item 3>
What about the Mediterranean lifestyle reduces mortality? Scientists find out (Advanced Science News, 2023-09-26T09:49:27+00:00)
Scientists unravel the factors of the Mediterranean lifestyle that lead to reduced mortality and how it can be adopted in non-Mediterranean populations.

Picture this: Olive oil, tomato, garlic, and an abundance of fruits — a delightful communal meal followed by a short nap. Throw in some sun and moderate warm
temperatures and you might find yourself transported to the idyllic Mediterranean.

But what if I told you that you bring the benefits of the Mediterranean lifestyle home with you, even if you live far from the region? Just like a cherished
souvenir brought back from holidays.

“The Mediterranean lifestyle represents a traditional way of living based on a plant-based diet rich in fruits, vegetables, legumes, nuts, whole grains, and
healthy oils (e.g., olive oil), moderated intake of fish, dairy and very low in red and processed meats or sweets along with food habits such as adding spices
instead of salt,” explained Mercedes Sotos-Prieto, assistant professor at the Department of Preventive Medicine, Public Health and Microbiology at the
Universidad Autónoma de Madrid.
</item 3>

<item 4>
See stunning images of STEVE and auroras from this weekend's powerful solar storm (Live Science: The Most Interesting Articles, 2023-11-09T14:51:14+00:00)
https://t.co/19Wt2BjIl1 #steve pic.twitter.com/6Vma3zeAfNNovember 6, 2023 See more

Editor's note: If you capture stunning photographs of the aurora (or any other night sky phenomenon) and would like us to consider featuring them on Space.com
please email them over to space@spacephotos.com.
</item 4>

<item 5>
Faith dilemma: How effective is positive thinking when life gets difficult? Pastor weighs in (FOX News - Lifestyle, 2023-10-28T09:00:12+00:00)
Positive thinking is not creating unrealistic expectations for other people and putting extra stress on them to be perfect."

Bradley said, "Positive thinking is a vital aspect of loving your neighbor, nourishing your mind, discerning between light and darkness, good and evil and right
and wrong."

"Positive thinking leads to taking action and improving situations. Positive thinking brings out the best in the people around you. Positive thinking rejects
excuses, takes responsibility, and overcomes setbacks."

The pastor went on to explain that Jesus brought more positivity than anyone — which is why it's important to keep faith aligned with that practice of positive
thinking.

CLICK HERE TO GET THE FOX NEWS APP

"Jesus exudes a trustworthy positivity that is full of meaning, faithfulness, and transformation," he noted.

"God renews our thinking and vision, empowers us to make intentional choices about our focus and perspective and trains us how to win the battle of our minds,"
he added.
</item 5>

<item 6>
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
</item 6>

<item 7>
How the conspiracy-fueled Epoch Times went mainstream and made millions (Hacker News, 2023-10-16T03:41:24+00:00)
Steinhauser said that a series of interviews and introductions with politicians and media figures at that year’s Conservative Political Action Conference
offered access to a wider conservative audience. The Epoch Times was a “supporting sponsor” for this year’s conference.

“They take advantage of every opportunity,” Steinhauser, who is not currently working for The Epoch Times, continued. “They studied digital marketing. They
learned how to work the system. And they did it. They're smarter than people give them credit for, and they’ve got the money to back it up.”

As a nonprofit, The Epoch Times is exempt from most federal taxes. Its mission, according to tax filings, is independent journalism, “outside of political
interests and the pursuit of profit, for the public benefit and to be truly responsible to society.”

Neither the chairman nor the editor-in-chief of The Epoch Times returned multiple requests for comment. Representatives for The Epoch Times have previously
defended it against critical reporting, labeling reports of the paper’s conservative mission, and its penchant for misinformation, “smears.”
</item 7>

<item 8>
Cell phone shocker as 97% of kids use their device during school hours and beyond, says study (FOX News - Health, 2023-10-01T09:05:26+00:00)
CLICK HERE TO GET THE FOX NEWS APP

It also provided additional context, noting the study was done with "Android phone users only, because Apple device tracking does not share with the research
community the names of specific non-Apple apps that young people commonly use."

Fox News Digital reached out to the group for further comment.
</item 8>

<item 9>
Patterns of Surface Warming Matter for Climate Sensitivity (Eos: Earth And Space Science News, 2023-10-31T12:03:09+00:00)
In other words, first, we need to improve our understanding of drivers of sea surface temperature patterns—decadal coupled variability; the pace and spatial
structure of ocean heat uptake; and forcing by aerosols, greenhouse gases, and volcanoes—as well as the relative timing of these drivers. An important goal is
to explain historical patterns quantitatively and to predict their likely future evolution. Second, we need to quantify the dependence of local and remote
top-of-the-atmosphere radiative fluxes on the magnitude, spatial scale, and sign (positive or negative) of surface temperature changes. Third, we have to
explain how ocean heat uptake and radiative feedback are connected on various timescales, both globally and regionally.

Interpreting Paleorecords Requires Caution

In the same way that the historical evolution of surface warming and the planet’s radiation budget inform Earth’s future only to a limited extent, analyses of
paleorecords for recent and deep time intervals must account for the pattern effect to be applicable to climate projections of the future.
</item 9>

<item 10>
10 scorching-hot discoveries made about the sun in 2023 (Live Science: The Most Interesting Articles, 2023-12-24T14:00:00+00:00)
The European Space Agency's Solar Orbiter spotted tiny jets of plasma, known as picojets, shooting from tiny dark spots on the sun, known as coronal holes. The
mini jets are smaller than other solar jets but still pack a punch, and researchers think that they provide the necessary energy to trigger gusts of solar wind
.
</item 10>

<item 11>
'We know far more about the deep ocean than the moon or Mars,' says explorer Jon Copley (Live Science: The Most Interesting Articles, 2023-09-28T11:01:16+00:00)
In a video interview with Live Science, Copley described the latest discoveries and where deep sea research is heading in a warming world.

Sascha Pare: Four years ago, when I was a student sitting in your deep sea ecology lectures, you had just published your first book, "Ask an Ocean Explorer"
(Hodder & Stoughton, 2019). That book had 25 chapters, each answering a question that people commonly ask you as a deep sea biologist. What did you set out to
do in "Deep Sea: 10 Things You Should Know"?

Related: Bizarre, alien-like creature discovered deep in Atlantic Ocean has 20 gangly arms

Jon Copley: This new book answers the top 10 questions that I know people have about the deep sea and also tackles some of the myths and popular misconceptions
that we sometimes hear.
</item 11>

<item 12>
Gen Z just saw the worst war in Israel in 50 years break out all over the internet, but they were raised on 'disturbing images' (Fortune,
2023-10-10T20:17:09+00:00)
But they’re not just reading about the detrimental effects of human-caused global warming, they’re living through the consequences themselves.

This summer reached record-breaking temperatures, with July being the hottest month the planet has seen in over 100,000 years. As a result, Arizona experienced
a monthlong heat wave with temperatures at or above 110 degrees every day. Deadly fires broke out across the Mediterranean; suffocating smoke from Canadian
wildfires blanketed New York City and the Northeast for days; and ice melt in the Arctic accelerated.

And extreme heat is likely here to stay—and get worse—unless countries can rapidly reduce their carbon emissions. That’s why Gen Z is more concerned with
sustainability than any generation before them.
</item 12>

<item 13>
'We know far more about the deep ocean than the moon or Mars,' says explorer Jon Copley (Live Science: The Most Interesting Articles, 2023-09-28T11:01:16+00:00)
When water is warmer, the metabolism of things living in the water runs faster and they use up oxygen more quickly, so that makes the problem even worse. And
thirdly, we know that the currents carrying oxygen down to the deep ocean are weakening , because melting ice sheets are making the water fresher and blocking
the formation of dense water than sinks.

Those currents take centuries to complete their journey, which means the changes we have already made are going to carry on being felt for centuries. The deep
ocean is already on track to have 10% less oxygen overall globally than it did in preindustrial times by 2400. It's hard to predict what the knock-on effects
are going to be, but they are going to be widespread and they are coming.

SP: You dedicate much of your time to communicating deep sea science with lay audiences. Why is that so important to you?

JC: I enjoy talking to people about the deep sea because it's not somewhere we think about every day.
</item 13>

<item 14>
A scientist reckons with climate grief (Yahoo News, 2023-12-24T13:06:02+00:00)
“Not as a NASA climate scientist. That’s really important for retaining my job.”)

He worries a third arrest could cost him.

“Do I keep doing science? Or do I, you know, keep engaging in risky activism and maybe lose that job?” Kalmus said.

Meanwhile, Kalmus has grown frustrated that more scientists aren’t agitating at protests and willing to face arrest. And his view of our climate predicament has
grown increasingly dark.

“It feels like it’s worse than I thought it would be in 2023,” Kalmus said, pointing to record-low Antarctic sea ice and record-high sea surface and land
temperatures as signs that Earth systems could be shifting more quickly than the scientific community can grasp.

In recent years, climate change has begun to sting Kalmus’ personal life.

In summer 2020, he sickened himself hiking in a California heat wave, then watched a wildfire burn a few miles from his California home, spewing smoke that left
his voice raspy and his head aching.
</item 14>

<item 15>
When do the clocks change in 2023? (The Independent - Life and Style, 2023-10-24T05:50:17+00:00)
Conversely, the switch from winter to summer time was found to have no effect.

People frequently report an increase in SAD and depressive symptoms in winter (Getty/iStock)

“This study shows that the transition from summer time to standard time was associated with an increase in the incidence rate of unipolar depressive episodes,”
the study authors concluded. “Distress associated with the sudden advancement of sunset, marking the coming of a long period of short days, may explain this
finding.”

A drop in heart attacks

Not everyone is convinced, however. Charlie Morley, author of Wake Up to Sleep, cites a 2014 study by the College of Cardiology, which reported a significant
drop in heart attacks in the 24 hours immediately following turning back the clocks.

“Fascinatingly, each year when the clocks go back for Daylight Saving and 1.6 billion people across 70 countries gain an extra hour in bed, there is a 21 per
cent decrease in heart attacks the next day,” he says.
</item 15>

<item 16>
See stunning images of STEVE and auroras from this weekend's powerful solar storm (Live Science: The Most Interesting Articles, 2023-11-09T14:51:14+00:00)
Red and green aurora above Penmon Lighthouse, Anglesey. (Image credit: Gareth Mon Jones)

"A whopper of a display on Anglesey tonight," Jones wrote on X. "my girlfriend was happy to see one of the best displays of the northern lights in a long time"

Philip McErlean witnessed the aurora borealis shine above the southern shores of Lough Neagh, Northern Ireland.

Pink and green lights above Lough Neagh, Northern Ireland. (Image credit: Philip McErlean)

"It was an exceptional night of aurora here in Northern Ireland and one of the best displays I have seen/photographed." McErlean told Space.com

Many skywatchers also took to X (formerly known as Twitter) to share their aurora encounters.

Space weather physicist Tamitha Skov was at a loss for words as she retweeted photographs of bright red auroras seen over Greece.

"Even though this #solarstorm peaked at a G3, such a view is indeed special.
</item 16>

<item 17>
Patterns of Surface Warming Matter for Climate Sensitivity (Eos: Earth And Space Science News, 2023-10-31T12:03:09+00:00)
Strong warming in regions of deep convection such as the western Pacific is communicated throughout the troposphere and leads to strong warming aloft, enhancing
radiative emission to space. In contrast, parts of the eastern Pacific have cooled. Warming aloft and cooling at the surface enhance the lower tropospheric
inversion strengths in the eastern Pacific and promote extensive shallow cloud cover that reflects solar radiation and keeps Earth relatively cool. At right is
a typical representation of climate change simulated with coupled climate models, which create their own surface warming pattern that differs from the observed
one. In coupled model simulations, warming aloft is less pronounced, and relative to the observed case, the lower tropospheric inversion strength is decreased,
and cloud cover is reduced through time. Both factors lead to less efficient cooling near Earth’s surface in models than in nature.

Feedbacks involving clouds and the atmospheric temperature structure are most sensitive to spatial differences in warming.
</item 17>

<item 18>
La desigualdad del estrés por calor (Eos: Earth And Space Science News, 2023-09-26T12:15:35+00:00)
“Encontramos que la disparidad actual era bastante consistente entre las ciudades: en más del 90% de las ciudades que consideramos, encontramos desigualdades a
la exposición al calor relacionadas tanto en los ingresos como en la raza”, dijo TC Chakraborty, científico de la Tierra en el Laboratorio Nacional del Noroeste
Pacífico y autor principal del estudio. Este tipo de información puede ayudar a los líderes de ciudad a usar mejores medidas de las disparidades del calor, así
como proteger a las poblaciones en mayor riesgo de exposición al calor.
</item 18>

<item 19>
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
</item 19>

<item 20>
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
</item 20>

<item 21>
Cavefish provide clues to the keto diet’s effect on autism-like behavior (Advanced Science News, 2023-11-01T08:00:00+00:00)
Ketones are known to create detectable increases in gene expression in cells. Pulling apart exactly how things like, diet, environment, genes and
neurotransmitters are linked is incredibly difficult but could reveal which pathways are best to target for autism treatments or could identify a specific
ketone which works more efficiently than others.

While the cavefish are not an exact model for human autism this work shows how these experiments shine light on the biology and evolution of these behavioral
conditions and offer new directions for researchers to follow.

Reference: Motoko Iwashita, et al. Metabolic shift toward ketosis in asocial cavefish increases social-like affinity, BMC Biology (2023), DOI:
10.1186/s12915-023-01725-9

Feature image credit: Masato Yoshizawa

Correction: This article was edited on November 2, 2023. Ryan Lee was originally described as working at the University of Hawai‘i Mānoa.
</item 21>

<item 22>
See stunning images of STEVE and auroras from this weekend's powerful solar storm (Live Science: The Most Interesting Articles, 2023-11-09T14:51:14+00:00)
"I had to try for a pano to fit it all in. This arc was right above my head at the time!" Hamil posted on X (formerly known as Twitter).

Brilliant aurora display last night at Glenarm - including my first sub auroral arc of solar cycle 25! I had to try for a pano to fit it all in. This arc was
right above my head at the time! pic.twitter.com/MLQOh8Lp14November 5, 2023 See more

But not all the light shows were auroras! During the peak of the storm, STEVE made an appearance for some!

STEVE is an aurora-like glow that often accompanies the northern lights, yet is a distinct phenomenon, according to the American Geophysical Union (AGU). The
acronym stands for Strong Thermal Emission Velocity Enhancement.
</item 22>

<item 23>
'We know far more about the deep ocean than the moon or Mars,' says explorer Jon Copley (Live Science: The Most Interesting Articles, 2023-09-28T11:01:16+00:00)
How worried are you about that?

JC: I think it's great that deep sea mining has made people care more about the deep ocean, but it hasn't actually started yet and research does not support
some of the more hyperbolic headlines.

Related: More than 5,000 new species found in 'pristine' deep-sea wilderness. But they could soon be wiped out.

There's a lot of research focused on how we're going to manage mining, if it does go ahead. And there are some habitat types in the deep ocean that we don't
need to do further research on, because we know they are so vulnerable. We know that we would risk species extinction at active hydrothermal vents, for example,
because they're a tiny habitat globally — just 50 square kilometers [19 square miles] — with more than 400 animal species not found in any other habitat type.
</item 23>

<item 24>
See stunning images of STEVE and auroras from this weekend's powerful solar storm (Live Science: The Most Interesting Articles, 2023-11-09T14:51:14+00:00)
Northern (polar) lights caused by geomagnetic storm seen in #Hayrabolu, #Tekirdağ, #Turkey.#aurora #solar #geomagneticstorm #jeomanyetik
#northernlights#kuzeyışıkları #AuroraborealisVideo @commandouz pic.twitter.com/DL7fJupRvANovember 5, 2023 See more

Travel and landscape photographer Paul Pichugin captured this incredible timelapse of the aurora australis lighting up the skies over Busselton, Western
Australia.

A timelapse video of the Aurora Australis over Busselton, Western Australia late last night and early this morning!#WesternAustralia #Aurora
pic.twitter.com/v8KG3UM7WbNovember 5, 2023 See more

Landscape photographer Alistair Hamill captured his first sub-auroral arc of solar cycle 25.
</item 24>

<item 25>
10 scorching-hot discoveries made about the sun in 2023 (Live Science: The Most Interesting Articles, 2023-12-24T14:00:00+00:00)
In addition to being the largest and most powerful object in the solar system , the sun is also one of the most enigmatic entities in our cosmic neighborhood,
which makes it hard for researchers to pin down exactly how it works. We are constantly learning new things about our home star, and 2023 has been no different.
From learning more about the upcoming solar maximum to uncovering ancient superflares and mysterious heartbeat signals, here are the top 10 things we've learned
about the sun this year.

Solar maximum is right around the corner

During the solar maximum (left), the sun is much more chaotic than during the solar minimum (right). (Image credit: NASA/Solar Dynamics Observatory)

The major news about the sun from this year is that we are fast approaching the solar maximum and that it's going to be more explosive than we initially
thought.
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
In addition to our growing knowledge of the pattern effect, we also have learned that radiative feedbacks depend on global mean temperature itself: Warming
Earth by 1 K from the LGM emphasizes different feedbacks (e.g., the sea ice albedo feedback) than warming by 1 K from a Miocene hothouse world or warming from 4
to 5 K in a high-emission scenario in a century or two from today (e.g., the water vapor feedback [Bloch-Johnson et al., 2021]). The pattern effect and the
feedback temperature dependence add uncertainties to estimates of climate sensitivity based on the paleorecord, but quantifying their effects would make these
records more relevant to constraining climate sensitivity and expected future warming.

Outstanding questions concern how representative pattern changes in the past century, the past millennium, or quasi-equilibrated times millions of years ago are
of expected future changes.
</item 27>

<item 28>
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
</item 28>

<item 29>
'We know far more about the deep ocean than the moon or Mars,' says explorer Jon Copley (Live Science: The Most Interesting Articles, 2023-09-28T11:01:16+00:00)
SP: Some of the chapters focus on dispelling misconceptions people might have about what's down there in the ocean. What, to your mind, is the biggest, most
pervasive myth about the deep sea?

JC: It's the idea that we know almost nothing about it. There's this very popular idea that we know more about the moon or Mars than the deep ocean. That's only
really true for one very specific aspect of knowledge — having a detailed map of the terrain of its solid surface — because the moon and Mars are not covered in
seawater, which blocks radar and means we have to use sonar in the deep ocean. Apart from that, we know far more about the deep ocean than those other places.

SP: The deep sea has attracted a lot of attention recently in the advent of deep sea mining . How worried are you about that?
</item 29>

<item 30>
10 scorching-hot discoveries made about the sun in 2023 (Live Science: The Most Interesting Articles, 2023-12-24T14:00:00+00:00)
The sun is smaller than we realized

The sun may not be quite as big as we thought. (Image credit: EVE, and HMI science NASA/SDO and the AIA, teams)

The outer edge of the sun's atmosphere, or corona, does not extend out quite as far as we previously thought , a study published in November revealed.

Until recently, the best way to measure the sun's corona was to observe it during a solar eclipse when it becomes clearly visible around the moon. But new
technologies have allowed scientists to measure the oscillations, or waves, that travel through the corona. These waves do not travel quite as far as expected.

The difference between the new findings and previous estimates is relatively small: The sun is likely somewhere between 0.03% and 0.07% smaller than we thought.
However, scientists say this could make a big difference in how we study our star.
</item 30>

<item 31>
'We know far more about the deep ocean than the moon or Mars,' says explorer Jon Copley (Live Science: The Most Interesting Articles, 2023-09-28T11:01:16+00:00)
The idea that chemosynthesis — where life is powered by a form of chemical energy instead of sunlight with photosynthesis — could sustain whole populations of
animal species was impossible, until we discovered hydrothermal vents and other, similar habitats.

Deep sea vents also glow very faintly — too faintly for the human eye to see, but bright enough that microbes can use it as an energy source. Again, it expands
our notion of what's possible in the cosmos, because you don't necessarily have to be that close to a bright star, potentially, to sustain life.

"Deep Sea: 10 Things You Should Know" is available in the U.K. to order on Amazon .

This interview has been condensed and lightly edited for length.

Deep sea creatures have evolved extreme strategies to cope with their environment. Read about the trials and tribulations of their sex lives in this excerpt
from "Deep Sea: 10 Things You Should Know."
</item 31>

<item 32>
Patterns of Surface Warming Matter for Climate Sensitivity (Eos: Earth And Space Science News, 2023-10-31T12:03:09+00:00)
Acknowledgments

The authors thank all participants of the US CLIVAR pattern effect workshop. M.Z.’s work was supported by the U.S. Department of Energy (DOE) Regional and
Global Model Analysis program area and was performed under the auspices of DOE by Lawrence Livermore National Laboratory under contract DE-AC52-07NA27344. P.C.
was supported by the UK Natural Environment Research Council, grants NE/T006250/1 and NE/V012045/1. T.A. was supported by the Met Office Hadley Centre Climate
Programme funded by the Department of Business, Energy and Industrial Strategy and received funding from the European Union’s Horizon 2020 research and
innovation program under grant agreement 820829. M.R. was supported by NASA under grant 80NSSC21K1042.

References

Andrews, T., et al. (2022), On the effect of historical SST patterns on radiative feedback, J. Geophys. Res.
</item 32>

<item 33>
See stunning images of STEVE and auroras from this weekend's powerful solar storm (Live Science: The Most Interesting Articles, 2023-11-09T14:51:14+00:00)
Wonder if the changing magnetic field of Earth and growing equatorial #auroral shows are playing a role here?" Skov wrote.

At a loss for words: #Aurora is gracing the skies over Greece. Even though this #solarstorm peaked at a G3, such a view is indeed special. Wonder if the
changing magnetic field of Earth and growing equatorial #auroral shows are playing a role here? https://t.co/eRA9wwlcEhNovember 6, 2023 See more

Auroras were even reported in Turkey.
</item 33>

<item 34>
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
What about the Mediterranean lifestyle reduces mortality? Scientists find out (Advanced Science News, 2023-09-26T09:49:27+00:00)
“Meals are something that happens around family and friends,” she continued. “The conviviality and social aspect are also characteristic. Physical activity is
important in the context of community life, and adequate rest including the typical short mid nap or siesta.”

Sotos-Prieto and researchers from the Universidad Autónoma de Madrid in Spain and the Harvard Chan School of Public Health in the USA are exploring the
feasibility and impact of adopting the Mediterranean diet and lifestyle among non-Mediterranean populations using locally available products and within their
own cultural contexts.

“We are seeing the transferability of the lifestyle [outside the Mediterranean] and its positive effects on health,” she added. The most significant perk? A 29%
lower risk of mortality in both men and women.

Breaking down the effects

Scientists stress that the Mediterranean diet should be understood more as a way of life than a mere dietary pattern with scientific evidence acquired over the
last four decades establishing its benefits on life expectancy, quality of life, and the prevention of several chronic diseases.
</item 36>

<item 37>
Patterns of Surface Warming Matter for Climate Sensitivity (Eos: Earth And Space Science News, 2023-10-31T12:03:09+00:00)
Res. Atmos., 127, e2022JD036675, https://doi.org/10.1029/2022JD036675.

Bloch-Johnson, J., et al. (2021), Climate sensitivity increases under higher CO 2 levels due to feedback temperature dependence, Geophys. Res. Lett., 48,
e2020GL089074, https://doi.org/10.1029/2020GL089074.

Forster, P., et al. (2021), The Earth’s energy budget, climate feedbacks, and climate sensitivity, in Climate Change 2021: The Physical Science Basis. Working
Group I Contribution to the Sixth Assessment Report of the Intergovernmental Panel on Climate Change, edited by V. Masson-Delmotte et al., pp. 923–1,054,
Cambridge Univ. Press, New York, https://doi.org/10.1017/9781009157896.009.
</item 37>

<item 38>
'They seemed primed to take over': How the Great Dying doomed the 'beast tooth' and set the stage for the dawn of the dinosaurs (Live Science: The Most
Interesting Articles, 2023-10-01T08:00:25+00:00)
Is this ancient event a possible analog for a sixth, human-caused, climate-change-driven mass extinction today? In answering this question, we will at times
work our way through some details of the science, but the payoff is that we will see not just that scientists are able to unravel such mysteries, but how they
do it.

In the late Proterozoic eon, around 550 million years ago, Earth had thawed out from a series of major glaciations, perhaps even global snowball conditions. The
end of the Proterozoic marked the beginning of a brand new era — the Paleozoic, which extended from around 540 million to 251 million years ago.

The first period of the Paleozoic — the Cambrian — saw a remarkable explosion in the diversity of life, known, appropriately, as the Cambrian explosion.
</item 38>

<item 39>
Patterns of Surface Warming Matter for Climate Sensitivity (Eos: Earth And Space Science News, 2023-10-31T12:03:09+00:00)
Gregory, J. M., et al. (2004), A new method for diagnosing radiative forcing and climate sensitivity, Geophys. Res. Lett., 31, L03205,
https://doi.org/10.1029/2003GL018747.

Gregory, J. M., et al. (2020), How accurately can the climate sensitivity to CO 2 be estimated from historical climate change?, Clim. Dyn., 54, 129–157,
https://doi.org/10.1007/s00382-019-04991-y.

Lin, Y., et al. (2021), The dominant contribution of Southern Ocean heat uptake to time-evolving radiative feedback in CESM, Geophys. Res. Lett., 48,
e2021GL093302, https://doi.org/10.1029/2021GL093302.

Rugenstein, M., et al.
</item 39>

<item 40>
Patterns of Surface Warming Matter for Climate Sensitivity (Eos: Earth And Space Science News, 2023-10-31T12:03:09+00:00)
For example, the cooling pattern during the Last Glacial Maximum (LGM) differed from the warming pattern observed currently and from those expected for the next
couple of decades and expected in the equilibrium following a doubling of carbon dioxide, not only in sign but also in the spatial distribution of magnitudes.
The LGM currently provides the best constraint on the upper bound of equilibrium climate sensitivity [Sherwood et al., 2020], and hence, the details of the
pattern effect matter greatly.

Outstanding questions concern how representative pattern changes in the past century, the past millennium, or quasi-equilibrated times millions of years ago are
of expected future changes.
</item 40>

<item 41>
Patterns of Surface Warming Matter for Climate Sensitivity (Eos: Earth And Space Science News, 2023-10-31T12:03:09+00:00)
Feedbacks calculated from observations or from atmosphere-only model simulations forced with the observed surface warming pattern over the past couple of
decades imply less warming than those from model simulations with a fully interactive ocean, which have the freedom to create their own surface warming patterns
[e.g., Gregory et al., 2020].

The third strand of research came from oceanography, showing that the atmospheric cooling effect of ocean heat uptake differs depending on where it occurs: One
unit of ocean heat uptake in high latitudes cools Earth more effectively than the same unit taken up by the low-latitude oceans. This difference is relevant
because the largest heat uptake by the ocean occurs at higher latitudes. The effect, termed ocean heat uptake efficacy, turns out to be another manifestation of
the dependence of radiative feedbacks on surface temperature patterns [Winton et al., 2010; Lin et al., 2021].
</item 41>

<item 42>
A scientist reckons with climate grief (Yahoo News, 2023-12-24T13:06:02+00:00)
He has been on a 15-year quest to halt climate change and has already oriented most everything in his life to minimize his own climate footprint and maximize
what he can do to push society to change.

Nothing has been enough.

And so this summer, as extreme heat and rainfall battered many American communities, Kalmus visited Maine searching for something different. He was looking not
for climate solutions, but for new ways to withstand climate change’s harms — and also to make peace with the grief that often feels inescapable for those who
reckon with global warming daily.

climate scientist exercise bicycle environmentalist (Evan Bush / NBC News)

That search brought him to an unusual community called the Possibility Alliance, a homestead where a small group of people is trying to figure out how to live
in a world headed for a breakdown (as they see it).

Its leaders eschew capitalism, grow much of their own food, and live without electricity. They’ve dedicated their lives to protest, living off the land as
simply as possible, and are preparing their community for ecological disaster and to host climate refugees.
</item 42>

<item 43>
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
</item 43>

<item 44>
NASCAR Might Have Just Saved Themselves With the $7.7 Billion Media Rights Deal (Essentially Sports, 2023-12-01T20:55:57+00:00)
Is the new media rights deal a game-changer for NASCAR?

ADVERTISEMENT Article continues below this ad

Just a couple of days back, NASCAR finalized a $7.7 billion deal with Fox Sports, NBC, Amazon, and Warner Bros. Discovery. With such a lucrative deal securing
seven years of revenue, surely it seems like a lot of money. But is that really the case?

NASCAR secured almost a 40% increase over their current media rights deal yet there’s something that doesn’t fit perfectly. Sports Business Journal journalist
Adam Stern recently cleared a few things out when he attended the Dirty Mo Live podcast. With the Cup Series already facing a 5% drop in viewership this year,
Stern discussed how the new deal could impact the ratings.

At first, the renowned journalist explained how the sanctioning body would have loved to stay with Fox Sports and NBC. However, given that it would have most
likely resulted in less money, NASCAR opted to explore other options.
</item 44>

<item 45>
Patterns of Surface Warming Matter for Climate Sensitivity (Eos: Earth And Space Science News, 2023-10-31T12:03:09+00:00)
Winton, M., K. Takahashi, and I. M. Held (2010), Importance of ocean heat uptake efficacy to transient climate change, J. Clim., 23, 2,333–2,344,
https://doi.org/10.1175/2009JCLI3139.1.

Wills, R. C. J., et al. (2022), Systematic climate model biases in the large-scale patterns of recent sea-surface temperature and sea-level pressure change,
Geophys. Res. Lett., 49, e2022GL100011, https://doi.org/10.1029/2022GL100011.

Zhou, C., et al. (2021), Greater committed warming after accounting for the pattern effect, Nat. Clim. Change, 11, 132–136,
https://doi.org/10.1038/s41558-020-00955-x.
</item 45>

<item 46>
La desigualdad del estrés por calor (Eos: Earth And Space Science News, 2023-09-26T12:15:35+00:00)
“No solo necesitamos entender mejor dónde hace calor, sino también cuáles son los factores socioeconómicos para los habitantes de esas zonas”, dijo Whitely
Binder. “Podemos comenzar a analizar lo que hay en las islas de calor y utilizarlo para comenzar a informar las decisiones políticas que vamos a tomar”.

—Rebecca Owen (@beccapox), Escritora de ciencia

This translation by Nel Rodriguez Sepulveda was made possible by a partnership with Planeteando. Esta traducción fue posible gracias a una asociación con
Planeteando.

This news article is included in our ENGAGE resource for educators seeking science news for their classroom lessons. Browse all ENGAGE articles , and share with
your fellow educators how you integrated the article into an activity in the comments section below.

Text © 2023. The authors. CC BY-NC-ND 3.0

Except where otherwise noted, images are subject to copyright.
</item 46>

<item 47>
Northern Lights: Here are the best tips to help you spot the stunning display in the US and abroad (FOX News - Lifestyle, 2023-10-08T08:30:36+00:00)
This winter, head north and bring your warm hat and mittens with you as you watch the stunning Northern Lights, or Aurora Borealis, vividly light up the sky.

The display is expected to be even stronger and brighter than it has been in the past because of the sun's recent activity.

"Recent observations of sunspots, a measure of how active the sun is, show a dramatic increase from this time last year, and we are approaching the expected
peak of the 11-year solar cycle in 2024 or 2025," New Scientist reported.

NORTHERN LIGHTS DAZZLE IN OVER HALF-DOZEN STATES: NEW YORK, MINNESOTA, ARKANSAS

"This means that over the next few months in the Northern Hemisphere, the Northern Lights will probably be stronger than they have been for at least a decade."
</item 47>

<item 48>
Patterns of Surface Warming Matter for Climate Sensitivity (Eos: Earth And Space Science News, 2023-10-31T12:03:09+00:00)
Early in the 2010s, a substantial discrepancy was noted between estimates of climate sensitivity derived from climate models and estimates based on the observed
warming record and radiative balance, the balance between incoming and reflected solar radiation and outgoing terrestrial radiation. Estimates based on observed
warming pointed to much lower values than those derived from models. A key breakthrough toward solving this conundrum has been the recognition of the pattern
effect, the process whereby climate sensitivity depends on the geographic pattern of surface warming. This advance was rated as one of the most promising
avenues for further constraining climate sensitivity in the future [Forster et al., 2021].

Forcing, Feedbacks, and Climate Sweet Spots

Adding greenhouse gases to Earth’s atmosphere leads to a global energy surplus (less terrestrial radiation escapes to space), referred to as forcing. To restore
the energy balance, the planet must warm.
</item 48>

<item 49>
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
</item 49>

<item 50>
A scientist reckons with climate grief (Yahoo News, 2023-12-24T13:06:02+00:00)
Twice, he’s been arrested during climate protests.

His social media posts often evoke heartbreak.

“We’re in the process of losing basically everything,” he wrote recently on X.

Is anyone listening?

climate scientist natural farming (Evan Bush / NBC News)

Not his suburban neighbors in North Carolina, who continue to drive emissions-belching SUVs to big-box stores. Perhaps not even some in the science community,
like those who kicked him out of the American Geophysical Union’s annual fall meeting last year after he unfurled a banner and protested on the major science
conference’s biggest stage.

He has grown increasingly frustrated with President Joe Biden, who signed the Inflation Reduction Act as his signature climate bill. Kalmus thinks it does too
little to shut out the fossil fuel industry.

(Rhodium Group, a nonpartisan think tank, estimates greenhouse gas emissions will drop 32%-42% below 2005 levels by 2030, well short of Biden’s own benchmark
for progress. The inflation bill is responsible for about a quarter of that projected decrease.)
</item 50>

<item 51>
X (formerly Twitter) is worst for disinformation, per EU analysis (TechCrunch, 2023-09-26T13:02:43+00:00)
Subscription revenues to a revamped Twitter Blue paid offering (now called X Premium) don’t appear to have been substantial enough to plug the ad gap — which
may explain Musk’s recent suggestion he plans to charge all users a small fee. However ending free access to X could be the final nail in the coffin of the
platform as a real-time information network if it triggers a further/final exodus of remaining legacy users whose knowledge and engagement lent Twitter its
original value.

Disinformation and spammers may rush in to fill the gap, generating a parody of activity, but without a critical mass of genuine users to pay attention and
contribute value and vitality — aka the life-blood of a bona fide information network — X really will mark the spot of Twitter’s demise.

Also today, a report by misinformation watcher NewsGuard found that a decision by Musk to remove labels denoting state-run or government-affiliated media
accounts led to a surge in propaganda spreading on X, with Russia’s RT seeing the biggest gains per the analysis.

From the report:
</item 51>

<item 52>
Northern Lights: Here are the best tips to help you spot the stunning display in the US and abroad (FOX News - Lifestyle, 2023-10-08T08:30:36+00:00)
Geomagnetic activity

When the geomagnetic field is active, the aurora will be brighter, stronger and further from the magnetic poles, according to the Space Weather Prediction
Center (SWPC).

CLICK HERE TO SIGN UP FOR OUR LIFESTYLE NEWSLETTER

The best time to see the Northern Lights is when the planetary K index is at an eight or nine and the aurora moves toward the equator, the weather service site
also said.

Location

There are so many places across the world to view the vivid display, but you'll want to make sure to find a location that has no obstructions.

Aim to find a place that has minimal tree lines or hills so that the northern horizon can be fully seen.

Darkness

Go at night, away from the city lights, in order to capture the best view of the Aurora Borealis.

CLICK HERE TO GET THE FOX NEWS APP

"The full moon will also diminish the apparent brightness of the aurora (not the actual brightness)," the SWPC continued.
</item 52>

<item 53>
A scientist reckons with climate grief (Yahoo News, 2023-12-24T13:06:02+00:00)
The inflation bill is responsible for about a quarter of that projected decrease.)

“He brags about how he thinks we should consider him a climate champion because he reentered the Paris accord. That Paris Agreement will take us to about 3
degrees Celsius of global heating,” Kalmus said. “I don’t think we’ll have a civilization at 3 degrees Celsius.”

(A 2022 United Nations report estimated global temperatures would rise between 2.1 and 2.9 degrees Celsius by 2100 if countries held to their climate
commitments. Many countries remain off that pace.)

Climate change is weighing on scientists, but also everyday Americans.

A 2022 poll found almost two-thirds of Americans say they have been affected by extreme weather they believe was at least partially due to climate change.

About 27% of Americans say they are “very worried” about climate change; another 27% just avoid the subject as best they can. One in 10 reported feeling
symptoms of anxiety or depression over climate change.
</item 53>

<item 54>
How the conspiracy-fueled Epoch Times went mainstream and made millions (Hacker News, 2023-10-16T03:41:24+00:00)
With the new bedfellows came a new revenue stream. Though Falun Gong practitioners had been a reliable source of small donations in previous years, in 2020 the
group started to receive gifts and grants from big money conservative donors.

While The Epoch Times is not required to list its donors, it reported $8.4 million in revenue from contributions and grants in 2020 and 2021. Tax documents from
that period filed by scores of donors, accessed through ProPublica’s nonprofit explorer, show some of those funds came from conservative donors and foundations.

In 2021, The Epoch Times received $55,750 from the National Christian Charitable Foundation, which connects anonymous donors with Christian causes, and $31,000
from Donors Trust, a fund for conservative and libertarian donors. Smaller donations came from individuals — real estate agents, investors and surgeons among
them — and small family foundations, most of which support right-wing causes, including evangelical Christian groups, anti-vaccine groups and far-right media
organizations.
</item 54>

<item 55>
How the conspiracy-fueled Epoch Times went mainstream and made millions (Hacker News, 2023-10-16T03:41:24+00:00)
Bauer, an assistant journalism professor at the University of Alabama who studies conservative media. “An entire new kind of ecosystem of Covid deniers and
skeptics overlapped with right-wing media and were citing and drawing heavily upon The Epoch Times.”

The Epoch Times’ subscription page began hosting glowing testimonials from Steve Bannon, Glenn Beck and the far-right Arizona congressman Paul Gosar. The
organization became a reliable source for misinformation around Covid, its treatments and the vaccines.

The Epoch Times was also an early and aggressive promoter of election misinformation, according to the Election Integrity Partnership, a coalition of
researchers that documented misinformation and the 2020 vote. The group cited the news organization as a “repeat spreader” of false and misleading voter fraud
stories as well as a major promoter of debunked conspiracy theories around Dominion voting machines and the “Stop the Steal” movement, aimed at overturning the
election results. Months after the election, The Epoch Times refused to acknowledge the results.

With the new bedfellows came a new revenue stream.
</item 55>

<item 56>
Patterns of Surface Warming Matter for Climate Sensitivity (Eos: Earth And Space Science News, 2023-10-31T12:03:09+00:00)
The paleorecord could further be crucial for understanding the timescales and relative importance of internal variability, forced response, and extratropical
forcing to rates of warming or cooling in the equatorial Pacific in nature and in climate models.

Should We Trust Model Patterns in Climate Change Scenarios?

Our understanding of the pattern effect raises the question of whether climate models can reproduce observed warming patterns. Coupled climate models simulate a
freely evolving ocean surface and hence have their own expression of internal variability. For example, we would not expect a coupled model to simulate El Niño
events at the same time as they happened in nature, except by chance. This feature complicates comparisons between models and observations, especially on
decadal timescales and beyond, for which we know little about the spectrum of internal variability in the real world.

Unfortunately, coupled climate models seem unable to simulate observed surface warming patterns across some key regions in which surface sensitivity modulates
clouds, even when they account for internal variability.
</item 56>

<item 57>
What about the Mediterranean lifestyle reduces mortality? Scientists find out (Advanced Science News, 2023-09-26T09:49:27+00:00)
DOI: 10.1016/j.mayocp.2023.05.031

Feature image credit: Brooke Lark on Unsplash
</item 57>

<item 58>
A scientist reckons with climate grief (Yahoo News, 2023-12-24T13:06:02+00:00)
While on his working vacation in Maine, Kalmus invited NBC News for a short visit to the community to see the crisis through the eyes of Americans taking it as
seriously as anyone.

The Possibility Alliance is an 11-acre homestead that operates without power, running water or a sewer system. The Hughes family, which operates the alliance,
pays only one monthly bill for landline phone service. (Evan Bush / NBC News)

Detoxifying

About a decade ago, Kalmus ditched a promising academic career in astrophysics to study the physics of climate change instead.

He made other changes too. He stopped flying, became a vegetarian and ditched gasoline-powered cars (he drives a Tesla), cutting his personal emissions by about
90%, according to his math.

It wasn’t a political statement, but a detoxification.

“Burning fossil fuels started to feel more and more disgusting,” he said.

Ethan Hughes, who operates the Possibility Alliance, rejects globalization and thinks capitalism is a ruinous symptom of “greed and separation.”
</item 58>

<item 59>
How the conspiracy-fueled Epoch Times went mainstream and made millions (Hacker News, 2023-10-16T03:41:24+00:00)
Through the early aughts, The Epoch Times grew from an online effort to a weekly physical newspaper, with a home base in New York and a TV production company,
New Tang Dynasty Television. It raised money from followers and was staffed by unpaid volunteers. It ran aggregated articles on international issues from Voice
of America next to Thanksgiving Day explainers, dispatches from Falun Gong parades, and exposés on atrocities alleged to have been committed by the Chinese
Communist Party.

By 2019, it had gone mostly digital and was spending millions of dollars on creating a network of Facebook pages and groups and running aggressive pro-Trump ad
campaigns. The move toward explicit support of Republicans, despite Li’s teachings to stay away from U.S. politics, was foreshadowed by Li’s comments at a Falun
Gong conference a year before.

Li said that Falun Gong’s media ought to put a “constructive” spin on the news, to advance the group’s aims.
</item 59>

<item 60>
'We know far more about the deep ocean than the moon or Mars,' says explorer Jon Copley (Live Science: The Most Interesting Articles, 2023-09-28T11:01:16+00:00)
We can go out at night and if we look at the sky, we might wonder about what's going on up there. But you can't glance into the deep sea in the same way, so it
has become a realm of myth and darkness. Even the names of the deepest bits of the deep sea — the abyssal plains and the hadal zone — evoke that kind of
underworld. It's nice to be able to shine a light on that for people and to highlight how our lives are connected to it.

The deep sea and the names we give some its features evoke "some kind of underworld," says Jon Copley. (Image credit: A. Martin UW Photography via Getty Images)

SP: Speaking of the sky, how does exploring the deep ocean inform the search for life outside our solar system ?

JC: Deep sea exploration has shown us that the range of conditions under which life can thrive is far greater than we imagined.
</item 60>

<item 61>
'We know far more about the deep ocean than the moon or Mars,' says explorer Jon Copley (Live Science: The Most Interesting Articles, 2023-09-28T11:01:16+00:00)
The deep sea has become a "realm of myth and darkness," says ocean explorer Jon Copley. (Image credit: inusuke via Getty Images)

Ocean explorer Jon Copley has completed dozens of dives to the darkest corners of the deep sea. Yet he is still amazed every time he encounters the strange life
forms that thrive there. Over the past 25 years, Copley has traveled to the world's deepest hydrothermal vents , to Antarctica's icy "midnight zone" and to
spectacular undersea mountain chains across the planet.

As a professor of ocean exploration and science communication at the University of Southampton in the U.K., Copley dedicates much of his time to addressing the
myriad questions and myths surrounding the deep sea. His new book "Deep Sea: 10 Things You Should Know" (Orion Publishing, 2023) takes a fascinating look at
some of the harshest habitats on Earth.
</item 61>

<item 62>
Patterns of Surface Warming Matter for Climate Sensitivity (Eos: Earth And Space Science News, 2023-10-31T12:03:09+00:00)
To restore the energy balance, the planet must warm. But warming causes changes in the climate system: The concentration of water vapor—a greenhouse gas—in the
atmosphere increases, the spatial coverage of highly reflective snow and sea ice decreases, and cloud properties change. These and other radiative feedbacks
amplify or dampen how much the planet warms in response to the forcing. Hence, for a given forcing, the feedbacks determine the climate sensitivity.

A degree of global warming spread out evenly will cause a different radiative response than if that same warming is concentrated in a climate sweet spot.

For decades, researchers assumed that global mean radiative feedbacks mostly depend on global mean temperature [Gregory et al., 2004].
</item 62>

<item 63>
Patterns of Surface Warming Matter for Climate Sensitivity (Eos: Earth And Space Science News, 2023-10-31T12:03:09+00:00)
The reason for the poor predictive power of the climate record from past decades is that the observed surface warming pattern caused feedbacks that were more
stabilizing than the ones projected for the future. The warming was particularly pronounced in the sweet spots of the western Pacific and the subtropical
eastern Pacific—a perfect combination for enhanced radiative damping (Figure 2, left). In particular, low-lying cumulus clouds in the eastern Pacific covered a
larger area and reflected more sunlight back to space than studies suggest they will in the future.

Difficulty in quantifying the pattern effect stems from uncertainties in observed surface temperature trends, the magnitude of ocean heat uptake, and the short
observational record of Earth’s energy budget.

Importantly, the measurement and magnitude of the observed pattern effect are still debated and uncertain.
</item 63>

<item 64>
A scientist reckons with climate grief (Yahoo News, 2023-12-24T13:06:02+00:00)
Kalmus, trailed by a reporter, buzzed around the homestead like a giddy kid, hiking back and forth to a home in an eco-village near the Possibility Alliance
where he was living and working on his research. He tramped down a forest trail in bare feet, paused work for a midday dip in a shady stream and never changed
his T-shirt.

He ground his coffee with a mortar and pestle, thumbed through a book of Enneagram personality types on the porch with his son Zane and listened to Ethan’s
stories about sailing across the Atlantic in a cargo ship to avoid the carbon emissions of flying.

“I feel met by Peter,” Sarah Wilcox-Hughes said of Kalmus. “I don’t feel like there are many people prioritizing the needs of the planet as he is and we are.”

Kalmus found life in Belfast, and at the Possibility Alliance, slower, richer and more connected to the natural world.
</item 64>

<item 65>
Founders, are events useful? (TechCrunch, 2023-10-13T19:05:37+00:00)
The article is well worth a read, to figure out in which circumstances you can expect a decent return on investment on your event-going antics.

Today’s newsletter is going to be a bit more to the point than usual: I’m laid up at home with pneumonia (yes, I really am an 86-year-old grandmother.
Surprise!), so forgive the antibiotics-addled ramblings this week. I hope I’ll be back with non-pharmaceutically-enhanced ramblings next week.

Artificial intelligence: Y’all just can’t get enough

Our most-read stories consistently continue to be about AI. No big surprise, perhaps, the AI hype cycle continues apace. This week there’s been a bunch of
stories about the seedy underbelly of AI, including how humans are part of the problem, continuing to trick AI systems into generating boobs and 9/11 memes. Oh,
humans. We spoke with investors to figure out whether the future of AI has hope for us beyond daft memes. (Spoiler alert: Yes.)
</item 65>

<item 66>
See stunning images of STEVE and auroras from this weekend's powerful solar storm (Live Science: The Most Interesting Articles, 2023-11-09T14:51:14+00:00)
"I took the tripod to the darkest spot of the office, which happens to be next to the radar, and took some memorable photos."

Meteorologist Angel Enriquez captured pink and green aurora above a round observatory in Glasgow, Montana. (Image credit: Angel Enriquez)

Astrophotographer Josh Dury saw red auroras from the Mendip Hills in Somerset, UK.

Red auroras from the Mendip Hills in Somerset, UK. (Image credit: Josh Dury)

"On the night of this shoot, I was scouting a number of locations where clear skies would permit." Dury told Space.com "With most of the South-West under cloud,
clear skies persisted on The Mendips. Making it possible to view a window to the aurora and capture the beautiful red pillars low on the north horizon."

Astrophotographer Gareth Mon Jones caught a stunning view of the aurora above Penmon Lighthouse, Anglesey.

Red and green aurora above Penmon Lighthouse, Anglesey.
</item 66>

<item 67>
Patterns of Surface Warming Matter for Climate Sensitivity (Eos: Earth And Space Science News, 2023-10-31T12:03:09+00:00)
The most pressing question is whether climate model simulations will be as far off from observations in the future as they have been relative to recent past
conditions (compare Figure 2, left and right). If this turns out to be the case, how will model biases in surface warming trends be reflected in radiative
feedbacks and global mean warming rates? We need to quantify whether coupled models compensate for their bias in the surface warming pattern and radiative
feedbacks through erroneous ocean heat uptake rates or aerosol forcings.

The advent of global coupled storm- and cloud-resolving models, which currently can simulate only a few months to years at a time, presents an exciting
opportunity. How do we evaluate surface warming patterns and radiative feedbacks in these simulations and compare them meaningfully to observations and coarser
resolution models, knowing that even several decades are not enough to robustly detect a forced trend in some regions?
</item 67>

<item 68>
Patterns of Surface Warming Matter for Climate Sensitivity (Eos: Earth And Space Science News, 2023-10-31T12:03:09+00:00)
The other end of the uncertainty range implies that the pattern effect might have been negligible over the past century and that it might apply only over
shorter timescales or in drastically different climate states.

Difficulty in quantifying the pattern effect stems from uncertainties in observed surface temperature trends, the magnitude of ocean heat uptake, and the short
observational record of Earth’s energy budget. Our incomplete quantitative understanding of how clouds react to their environment and how these dependences are
represented in the highly parameterized climate models further limits our ability to quantify the full range of the possible and recently realized pattern
effect.

Pressing, fundamental questions for climate dynamics concern how surface temperature patterns come about, how Earth’s radiation budget depends on the details of
the surface temperature patterns, and the extent to which the two depend on each other.
</item 68>

<item 69>
Is the Coverage on Taylor Swift and Travis Kelce’s Romance Nothing but Hype or a Pivotal Shift in NFL’s Century-Old Game Plan Towards Global Recognition?
(Essentially Sports, 2023-10-25T21:30:41+00:00)
From Colin Kaepernick taking a knee during the national anthem to protest against racism, to domestic violence by players, to the Deflategate and Bountygate
scandals. But there have been bigger crises as well. The Union of Concerned Scientists accused the NFL of trying to intimidate scientists studying the link
between CTE and pro football. The NFL is already way past other leagues in terms of revenue, and now with the pivotal shift in its strategy, “America’s favorite
pastime” is on its way to world domination.

ADVERTISEMENT Article continues below this ad

Editorial Disclaimer: The views expressed are those of the author and do not necessarily reflect the views of EssentiallySports.

Watch This Story: Will Patrick Mahomes Eclipse Tom Brady as the NFL Goat? Travis Kelce Responds
</item 69>

<item 70>
See stunning images of STEVE and auroras from this weekend's powerful solar storm (Live Science: The Most Interesting Articles, 2023-11-09T14:51:14+00:00)
(Image credit: Debby Thorne)

"I am lucky to have seen the Aurora many times as used to live on the west coast of Scotland — and lucky to still see them on the Moray Firth where we live
now." Thorne told Space.com "But I have to say the display last night was incredible"

"I've never seen such bright pinks — usually greens with faint pink. I never tire of seeing them and often feel overwhelmed by this amazing thing going on in
the sky and we are but a dot. I often wonder what our ancestors must have made when they saw the sky dancing, I just feel incredibly lucky to be able to
experience it from my back door in Scotland." Thorne continued.

Meteorologist Angel Enriquez was working the evening shift at the National Weather Service in Glasgow, northeast Montana when his colleague alerted him to the
aurora light show.

"A fellow coworker was out gathering her own pictures when she texted 'GO OUTSIDE NOW'" Enriquez told Space.com.
</item 70>

<item 71>
What about the Mediterranean lifestyle reduces mortality? Scientists find out (Advanced Science News, 2023-09-26T09:49:27+00:00)
This type of chart illustrates situations in which low values of one variable (in this case, a short nap duration) lead to a decrease in the values of the
second variable (incidence of cardiovascular events), while the trend reverses at higher values.

“Short naps, which range from 0 to 30 minutes, were associated with lower incident cardiovascular disease,” said Sotos-Preito. “An inverse association between
short naps and mortality and cardiovascular diseases was found in our previous publications.”

When asked for a definitive answer as to whether napping was indeed beneficial or not, Sotos-Prieto indicated that more research is needed in this regard.

Adapting to the lifestyle

The challenge remains in how to put these results into practice in other countries with different, deep-rooted customs. Cultural adaptation of beneficial
practices is essential to make the Mediterranean diet and habits more appealing and practical for diverse populations in non-Mediterranean countries.
</item 71>

<item 72>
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
</item 72>

<item 73>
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
</item 73>

<item 74>
SBF Trial: The latest updates from the FTX collapse’s courtroom drama (TechCrunch, 2023-10-06T17:22:02+00:00)
You can also follow along with her and the TechCrunch team’s coverage in the Chain Reaction newsletter, which drops Thursdays at 12 p.m. PT, and the Chain
Reaction podcast, which will hit your feed every Thursday.

How to follow the SBF trial

The trial kicked off with jury selection October 3. From there, access to the proceedings is limited, as no devices are allowed; reports are being physically
put together within the courtroom (or sent to overflow rooms).

Beyond our daily coverage, additional expertise and commentary will live on TechCrunch+. There, you can find stories like this in-depth breakdown of what to
expect from both sides of the SBF case, where the prosecution and defense could gain ground or fall short in their arguments and what the takeaways were from
the opening arguments.

SBF trial: What we learned in week three

The third week of the trial featured a couple of noteworthy moments for the prosecution, including FTX’s former general counsel Can Sun.
</item 74>

<item 75>
What about the Mediterranean lifestyle reduces mortality? Scientists find out (Advanced Science News, 2023-09-26T09:49:27+00:00)
“One way to start could be to emphasize the use of fresh, local products and ingredients in Mediterranean-style meals,” said Sotos-Prieto. “[But] changing
dietary habits and lifestyle is a gradual process, and affordability is also an important question.”

Other questions remain as to how governments should invest in introducing new healthy habits, which ones should be given preference, and how much change is it
enough to start seeing benefits.

The task is not simple since culture can define anything from ingredients and recipes to different social habits and work-life schedules. But Sotos-Prieto is
optimistic.

“I think that picking realistic goals, even if small, and sustaining them over time can make a difference [in public health],” concluded Sotos-Prieto.

Reference: Maroto-Rodriguez J. et al., Association of a Mediterranean Lifestyle With All-Cause and Cause-Specific Mortality: A Prospective Study from the UK
Biobank, Mayo Clinic proceedings (2023).
</item 75>

<item 76>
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
</item 76>

<item 77>
Patterns of Surface Warming Matter for Climate Sensitivity (Eos: Earth And Space Science News, 2023-10-31T12:03:09+00:00)
Importantly, the measurement and magnitude of the observed pattern effect are still debated and uncertain. The current best estimate is that the radiative
feedback or damping under idealized, long-term carbon dioxide forcing is 0.5 ± 0.5 watt per square meter per kelvin weaker than the radiative feedback seen
since the late 1800s [Andrews et al., 2022]; 0.5 watt per square meter per kelvin is similar in magnitude to the single radiative feedbacks that the pattern
effect modifies. The wide range of uncertainty opens two contrasting possibilities: The pattern effect might have acted to retard global warming fairly
strongly—in other words, mean global warming might have been much higher by now if the recent surface warming had come about in a different spatial pattern.
This possibility implies that the pattern effect has the potential to influence future near-term warming rates strongly as the surface warming pattern evolves.
</item 77>

<item 78>
10 scorching-hot discoveries made about the sun in 2023 (Live Science: The Most Interesting Articles, 2023-12-24T14:00:00+00:00)
However, much more work is needed before any concrete conclusions can be made.

'Ghost particles' could reveal hidden dark matter

Neutrinos spat out by the sun could lead us to a hidden treasure trove of dark matter. (Image credit: Artistic rendering by Christopher Dessert, Nicholas L.
Rodd, Benjamin R. Safdi, Zosia Rostomian (Berkeley Lab), based on data from the Fermi Large Area Telescope.)

The sun may be harboring hidden particles of dark matter in its fiery guts and neutrinos , or "ghost particles" that are spat out by the sun, could be the key
to finding them , a pre-print paper published in August suggested.

Dark matter is an elusive type of matter whose identity is still a mystery to scientists. Dark matter rarely interacts with regular matter or light but when it
does it is theorized to emit neutrinos, which have almost no mass and no electrical charge.
</item 78>

<item 79>
Faith dilemma: How effective is positive thinking when life gets difficult? Pastor weighs in (FOX News - Lifestyle, 2023-10-28T09:00:12+00:00)
He said turning to Jesus for a deeper meaning and learning to not take his "first thoughts" for fact was crucial to his overall mental health.

"The Word of God is living and active, bringing strength, courage, wisdom, and protection," he said.

"God's thoughts and ways are higher than ours, but when we spend time, each day reading His Word and listening to the voice of the Good Shepherd, we are filled
with new thoughts that change the trajectory of our lives."

Bradley also shared his dos and don'ts of positive thinking.

He said it's not "denial and pretending that there are no challenges," he said.

"Positive thinking is not flattery and frivolous compliments."

CLICK HERE TO SIGN UP FOR OUR LIFESTYLE NEWSLETTER

Rather, positive thinking is realistic, full of truth and love — and aligned with heaven and scripture.

"Positive thinking is not self-consumption, self-absorption or selfishness. Positive thinking is not creating unrealistic expectations for other people and
putting extra stress on them to be perfect."
</item 79>

<item 80>
See stunning images of STEVE and auroras from this weekend's powerful solar storm (Live Science: The Most Interesting Articles, 2023-11-09T14:51:14+00:00)
The acronym stands for Strong Thermal Emission Velocity Enhancement. STEVE is caused by hot (5,400 degrees Fahrenheit or 3000 degrees Celsius) streams of gas
snaking through Earth's magnetosphere. When these streams are energized by geomagnetic storms they emit light, according to spaceweather.com.

Steven lomas managed to photograph mysterious STEVE above Dunstanburgh Castle Northumberland, UK.

Image 1 of 3 (Image credit: Steven lomas) (Image credit: Steven lomas) (Image credit: Steven lomas)

"It was the strongest display of the aurora that I have seen in 8 years of photography" lomas told Space.com. "The highlight was seeing the corona and also
STEVE!"

lomas also captured quite the mythical scene with vibrant green and red auroras dancing over Dunstanburgh Castle.
</item 80>

<item 81>
Patterns of Surface Warming Matter for Climate Sensitivity (Eos: Earth And Space Science News, 2023-10-31T12:03:09+00:00)
Rugenstein, M., et al. (2020), Equilibrium climate sensitivity estimated by equilibrating climate models, Geophys. Res. Lett., 47, e2019GL083898,
https://doi.org/10.1029/2019GL083898.

Senior, C. A., and J. F. B. Mitchell (2000), The time-dependence of climate sensitivity, Geophys. Res. Lett., 27, 2,685–2,688,
https://doi.org/10.1029/2000GL011373.

Sherwood, S. C., et al. (2020), An assessment of Earth’s climate sensitivity using multiple lines of evidence, Rev. Geophys., 58, e2019RG000678,
https://doi.org/10.1029/2019RG000678.
</item 81>

<item 82>
See stunning images of STEVE and auroras from this weekend's powerful solar storm (Live Science: The Most Interesting Articles, 2023-11-09T14:51:14+00:00)
Image 1 of 3 (Image credit: Steven lomas) (Image credit: Steven lomas) (Image credit: Steven lomas)

Photographer Martin McKenna (Nightskyhunter) took to X to post some awesome STEVE photographs.

"I've been observing aurora since 1998 with 180 displays and this is my first sighting, what a show!" McKenna wrote on X.

Spectacular sight over Swatragh last night in the form of STEVE (proton arc) extending across the entire sky from W to E and flaring near Jupiter. I've been
observing aurora since 1998 with 180 displays and this is my first sighting, what a show!
</item 82>

<item 83>
Patterns of Surface Warming Matter for Climate Sensitivity (Eos: Earth And Space Science News, 2023-10-31T12:03:09+00:00)
The first strand came from analyses of climate feedbacks and sensitivity in model simulations of unequilibrated, transient climate change. If feedbacks were
constant, the expected equilibrium temperature change (climate sensitivity) could be estimated using a very simple energy balance model that linearly
extrapolates the relationship between global temperature change and radiative imbalance [e.g., Gregory et al., 2004]. When longer, fully equilibrated
simulations became available, it became evident that the simple estimation methods assuming constant feedbacks systematically underestimate the actual
equilibrium climate sensitivity. The reason for this underestimation is indeed the evolution of the surface warming pattern, which initially emphasizes more
stabilizing radiative feedbacks but later, during equilibration, emphasizes less stabilizing radiative feedbacks [e.g., Senior and Mitchell, 2000; Rugenstein et
al., 2020].

The second strand related the idea of constant feedbacks to the efforts of estimating equilibrium climate sensitivity from the historical record, as mentioned
above.
</item 83>

<item 84>
See stunning images of STEVE and auroras from this weekend's powerful solar storm (Live Science: The Most Interesting Articles, 2023-11-09T14:51:14+00:00)
Skywatchers worldwide were treated to a magnificent aurora light show over the weekend as northern lights were reported as far south as Greece and Turkey.

The colorful aurora displays were triggered by a strong geomagnetic storm that peaked as a strong G3 on Nov. 5 at 12:40 p.m. EST (1740 GMT) on the 5-grade scale
used by the U.S. National Oceanic and Atmospheric Administration (NOAA) to assess the severity of space weather events.

Geomagnetic storms are disturbances to Earth's magnetic field caused by solar material from coronal mass ejections (CME) — large expulsions of plasma and
magnetic fields from the sun's atmosphere. This particular geomagnetic storm was triggered by not one but two CMEs that slammed into Earth on Nov 4 and Nov. 5,
according to spaceweather.com.
</item 84>

<item 85>
'We know far more about the deep ocean than the moon or Mars,' says explorer Jon Copley (Live Science: The Most Interesting Articles, 2023-09-28T11:01:16+00:00)
The shorter format is an opportunity to focus and update the information — there have been quite a few discoveries in lots of different aspects of deep sea
biology since I wrote "Ask an Ocean Explorer."

We know far more about the deep ocean and its inhabitants than about the moon or Mars, says Jon Copley. (Image credit: Giordano Cipriani via Getty Images)

SP: Research has made great strides in recent years, I'm sure. What are some of the most exciting, new discoveries you discuss in the book?

JC: We're finding out a lot more about how deep sea animals interact with each other and their environment. An area where we've seen a lot of interesting papers
over the past five years has been in sensory ecology — realizing how animals perceive their environment, how they respond to that, how they avoid being seen by
predators... It was nice to bring some of those together in a couple of the chapters.
</item 85>

<item 86>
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
</item 86>

<item 87>
Travis Kelce admits the NFL is overdoing it with their Taylor Swift coverage (The Independent - Life and Style, 2023-10-04T19:58:00+00:00)
“The Taylor Swift and Travis Kelce news has been a pop cultural moment we’ve leaned into in real time, as it’s an intersection of sport and entertainment, and
we’ve seen an incredible amount of positivity around the sport.”

“The vast majority of our content has remained focused on the game, our players and variety of other initiatives, including our Toy Story Funday Football
alt-cast, the international games and more,” they continued.
</item 87>

<item 88>
Patterns of Surface Warming Matter for Climate Sensitivity (Eos: Earth And Space Science News, 2023-10-31T12:03:09+00:00)
However, they also depend on the spatial pattern of surface warming: Much like applying a force uniformly over someone’s entire body will elicit a very
different reaction than tickling the soles of that person’s feet, a degree of global warming spread out evenly will cause a different radiative response than if
that same warming were concentrated in a climate sweet spot (a location where surface warming produces efficient radiative damping).

A wide variety of processes affect the evolution of surface temperature, from greenhouse gas forcing and regional aerosol forcing to natural oscillations
involving the ocean and atmosphere to the continental boundary conditions and the extent of ice sheets and sea ice. The pattern of surface temperature change
over the past 40 or so years featured a pronounced spatial structure, with some locations even cooling in spite of the global mean warming on the order of 1 K
(Figure 2, bottom left).

Fig. 2. At left is the surface and vertical structure of warming observed over the past few decades in the tropical Pacific.
</item 88>

<item 89>
Fasting could reduce signs of Alzheimer’s disease, studies suggest: ‘Profound effects’ (FOX News - Health, 2023-12-06T11:25:40+00:00)
One major limitation of the study is that it uses animal models that only represent certain aspects of disease and "do not present comorbidities or other
clinical diseases associated with aging, which are very common in Alzheimer’s patients," noted Desplats.

"Furthermore, the study was done under strictly controlled conditions that did not resemble the variety of people’s habits and environments," she added.

THE 8 BIGGEST ALZHEIMER’S DISEASE MYTHS — AND THE TRUTHS BEHIND THEM

The researchers hope that the public recognizes the importance of the circadian clock in regulating many aspects of health .

"Sustaining healthy sleep and eating habits that are more synchronized with the natural environment are vital in a society that is constantly exposed to food,
light and shift work," said Desplats.

Previous studies have supported this association between fasting and reduced Alzheimer’s risk.
</item 89>

<item 90>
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
</item 90>

<item 91>
A scientist reckons with climate grief (Yahoo News, 2023-12-24T13:06:02+00:00)
Months later, after returning “kicking and screaming” to the “quote-unquote real world,” Kalmus was planning a return trip to the Possibility Alliance over the
winter holidays.

He was still mulling why the Possibility Alliance’s “low energy” lifestyle had felt so meaningful and what was missing from modern life.

Ethan Hughes his goats out to

“Everything is too fast,” Kalmus said. “It’s obvious to a lot of people, but it’s a new revelation to me. There’s nothing more important in life than
relationships.”

This article was originally published on NBCNews.com
</item 91>

<item 92>
Fasting could reduce signs of Alzheimer’s disease, studies suggest: ‘Profound effects’ (FOX News - Health, 2023-12-06T11:25:40+00:00)
Based on these findings, Longo recommends that people talk to their neurologist about considering fasting-mimicking diets and other nutrition-based approaches
in support of standard-of-care drugs and therapies.

"Especially for Alzheimer’s disease, for which pharmacological interventions have had very limited efficacy, it will be very important to continue to study
fasting-mimicking diets and other dietary interventions that can make drugs more effective," he added.

Desplats, lead author of the UC San Diego study, told Fox News Digital that Longo’s studies are on a similar track, demonstrating the connection between
metabolism, fasting and brain health.

"The main difference is that we tested an approach that does not require calorie reduction, which may be more sustainable and safer for older people whose
metabolisms are already impacted by aging changes," she said.

COLORADO WOMAN WITH ALZHEIMER’S IS STILL VIBRANT AFTER MORE THAN 4 YEARS: ‘I REFUSE TO SURRENDER’

Dr.
</item 92>

<item 93>
'They seemed primed to take over': How the Great Dying doomed the 'beast tooth' and set the stage for the dawn of the dinosaurs (Live Science: The Most
Interesting Articles, 2023-10-01T08:00:25+00:00)
Dinosaurs, it turns out, were direct beneficiaries of the P-T extinction event.

Midway through the Paleozoic, around 420 million years ago, we saw the emergence of plants with roots, stems, and leaves, which as we now know helped accelerate
chemical weathering by producing acids that dissolve rock, helping cycle water from the soil back into the atmosphere. This may have led to a slow, steady
decrease in atmospheric CO2 levels through the late Paleozoic. The spread of these vascular plants, however, also led to a new source of organic matter that
could be buried on land or carried off in rivers for ocean burial. Increased burial of organic matter causes rising atmospheric oxygen levels because that
organic matter is the product of photosynthesis, which splits up oxygen and carbon atoms. The carbon, once buried, is no longer available to cannibalize the
liberated oxygen.
</item 93>

<item 94>
Patterns of Surface Warming Matter for Climate Sensitivity (Eos: Earth And Space Science News, 2023-10-31T12:03:09+00:00)
One of the grand challenges in climate science is to reduce uncertainty in estimates of climate sensitivity, which quantifies how much Earth’s surface warms in
response to a doubling of carbon dioxide relative to preindustrial levels. This uncertainty is large because climate sensitivity aggregates myriad processes,
from microscale aerosol-cloud interactions to planetary-scale atmospheric and ocean circulations, into one number. Clouds, which are notoriously difficult to
measure and simulate, are the main driver of the uncertainty.

Various lines of evidence are used to estimate climate sensitivity, including climate model simulations of varying complexity, observations over the past
century, proxies that measure climate change in the distant past, and theory. The likely range of estimates of climate sensitivity was stubbornly constant at a
distressingly imprecise 1.5–4.5 K for several decades, but the research community’s efforts have recently chipped away at this range (Figure 1).
</item 94>

<item 95>
EU fires urgent warning at Elon Musk’s X over illegal content and disinformation following Hamas attacks (TechCrunch, 2023-10-10T23:47:38+00:00)
But at the time of writing, Musk had engaged in a bit of a dance of his own with the news of the EU’s warning by responding to a critical tweet posted to X by
journalist Glenn Greenwald, who attacked the EU’s new “censorship law,” as he dubbed the DSA — which he claimed would be used to “punish X.”

In reply to Greenwald, Musk avoided expressing the same trenchant criticism of the EU’s approach but invited yet more relativism — writing: “Let the public hear
exactly what this disinformation consists of and decide for themselves.”

He then went on to sew doubt that disinformation is something that can be independently arbitrated at all, implying fact-checking is just a convenient exercise
for targeting different opinions — so essentially echoing Greenwald’s position — by claiming that “many times” the “official fact-checker” has been found making
false statements, before adding a rhetorically empty offer that “Maybe this is the case here, maybe not” for good, plausible deniability measure.
</item 95>

<item 96>
A scientist reckons with climate grief (Yahoo News, 2023-12-24T13:06:02+00:00)
He is fixated on them.

Kalmus, 49, thinks civilization is on the path to break down, the Biden administration is clueless on climate, and that he might get fired from his job at NASA
if he is arrested for a third time protesting what he views as downright madness: the continued use of fossil fuels.

Kalmus visited the seaside town of Belfast, Maine, in July and August to visit the Possibility Alliance homestead as he looked for inspiration on how to best
live with the effects climate change. (Evan Bush / NBC News)

“It’s kind of weird and lonely,” he said. “People don’t want to talk about this stuff at parties.”

Kalmus, whose strident tweets reach some 340,000 followers on X, is at the vanguard of a group of scientists who are increasingly disillusioned and growing
convinced that more radical action is needed to wake up political leaders.
</item 96>

<item 97>
Patterns of Surface Warming Matter for Climate Sensitivity (Eos: Earth And Space Science News, 2023-10-31T12:03:09+00:00)
Author Information

Maria Rugenstein (maria.rugenstein@colostate.edu), Colorado State University, Fort Collins; Mark Zelinka, Lawrence Livermore National Laboratory, Livermore,
Calif.; Kristopher B. Karnauskas, University of Colorado Boulder; Paulo Ceppi, Imperial College London, London; and Timothy Andrews, Met Office Hadley Centre,
Exeter, U.K.

Citation: Rugenstein, M., M. Zelinka, K. B. Karnauskas, P. Ceppi, and T. Andrews (2023), Patterns of surface warming matter for climate sensitivity, Eos, 104,
https://doi.org/10.1029/2023EO230411. Published on 31 October 2023.

Text © 2023. The authors. CC BY-NC-ND 3.0

Except where otherwise noted, images are subject to copyright. Any reuse without express permission from the copyright owner is prohibited.
</item 97>

<item 98>
See stunning images of STEVE and auroras from this weekend's powerful solar storm (Live Science: The Most Interesting Articles, 2023-11-09T14:51:14+00:00)
5, according to spaceweather.com.

During a solar storm, energized particles from the sun slam into Earth's atmosphere at speeds of up to 45 million mph (72 million km/h) and our planet's
magnetic field funnels the particles toward the poles. The supercharging of molecules in Earth's atmosphere triggers the colorful spectacles, which usually
remain limited to areas at high latitudes for the aurora borealis (northern lights) and the aurora australis (southern lights).

Below, we take a look at some of the best aurora photos captured by skywatchers around the world.

Debby Thorne captured this beautiful display from Cullen on the Moray Firth in Scotland with an iPhone 14 Pro in night mode on Nov. 5.

Vibrant pink aurora display from Cullen on the Moray Firth in Scotland looking towards Bow Fiddle Rock.
</item 98>

<item 99>
Patterns of Surface Warming Matter for Climate Sensitivity (Eos: Earth And Space Science News, 2023-10-31T12:03:09+00:00)
Feedbacks involving clouds and the atmospheric temperature structure are most sensitive to spatial differences in warming. Deep convection in the warmest
tropical regions readily communicates surface conditions upward throughout the troposphere (up to about 10–15 kilometers) and then horizontally across much of
the globe, making the western Pacific a climate sweet spot. This warmer air sitting atop the relatively cool waters in the eastern Pacific or Southern Ocean
acts to stabilize the lowermost troposphere, allowing more extensive low-lying stratus and stratocumulus clouds to develop. Because of their location and
structure, these low clouds efficiently cool the planet and offset some of the initial warming (Figure 2, top left).

Approaching the Problem from Different Angles

Three strands of research have converged over the past few years, highlighting that understanding the pattern effect benefits from contributions from virtually
all climate research communities.

Historically, three strands of research have highlighted the dependence of radiative feedbacks on the surface warming pattern.
</item 99>

<item 100>
X (formerly Twitter) is worst for disinformation, per EU analysis (TechCrunch, 2023-09-26T13:02:43+00:00)
Under Musk, X has pushed the use of an existing crowdsourced fact-checking feature (rebranded as Community Notes) which essentially seeks to outsource the issue
to a hands-length process of aggregating views from platform users, some of which may be appended as contextual notes to dubious tweets. At the same time the
erratic billionaire has set about removing signals Twitter users were previously able to rely on to help assess the quality of information tweets contained,
such as removing state-affiliated media labels from propaganda outlets and replacing legacy account verifications with pay-to-play.

X was contacted for a response to the EU’s analysis of the ratio of disinformation it’s spreading. It replied with an automated email reading: “Busy now, please
check back later.”
</item 100>
=== END ITEM id=dccebda1e2352781 ===
