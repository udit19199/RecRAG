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

=== ITEM id=352c6b506302eb67 ===
Gold sentences and facts:
Sentence 0: One of the major sources of Gen Z’s distress, of course, is climate change.
  Fact 0.0: Climate change is one of the major sources of Gen Z's distress.
Sentence 1: In other words, first, we need to improve our understanding of drivers of sea surface temperature patterns—decadal coupled variability; the pace and spatial structure of ocean heat uptake; and forcing by aerosols, greenhouse gases, and volcanoes—as well as the relative timing of these drivers.
  Fact 1.0: We need to improve our understanding of the drivers of sea surface temperature patterns.
  Fact 1.1: Improving the understanding of drivers of sea surface temperature patterns is the first step.
  Fact 1.2: One driver of sea surface temperature patterns is decadal coupled variability.
  Fact 1.3: Another driver is the pace of ocean heat uptake.
  Fact 1.4: Another driver is the spatial structure of ocean heat uptake.
  Fact 1.5: Another driver is forcing by aerosols.
  Fact 1.6: Another driver is forcing by greenhouse gases.
  Fact 1.7: Another driver is forcing by volcanoes.
  Fact 1.8: We need to improve our understanding of the relative timing of these drivers.

Retrieved items:
<item 1>
People are turning to Snap Map for firsthand perspectives from Gaza (TechCrunch, 2023-11-03T17:24:18+00:00)
Snap Map has served as an alternative source of eyewitness accounts during times of social unrest, as young people increasingly perceive news media reporting as
“biased.” Trust in legacy media is waning in younger generations — a 2022 Pew Research Center survey found that American adults under 30 trust information from
social media nearly as much as they trust information from national news outlets. A report conducted by the Knight Foundation earlier this year concluded that
perceptions of political bias in news have increased, and young people hold more negative perceptions of news media than their predecessors. Younger people also
consume the most online news, but report the lowest trust in national news outlets.

Although Snapchat isn’t immune to misinformation, it’s worth noting that spreading fake content via Our Story isn’t as easy as reposting a video on X or TikTok.
Users can upload content from their camera roll to their own Stories, but it won’t be eligible for Our Stories. Snap encourages users to “capture what’s
happening” around them to increase their chances of making it to Our Stories.
</item 1>

<item 2>
Want to help your kids achieve their potential? This expert has some advice (The Age, 2023-12-01T18:00:00+00:00)
“Often a really big mistake parents make is they impose the models of career success that were relevant when they were finishing school,” says the 42-year-old
father of three. Loading For instance, before the global financial crisis, he witnessed parents telling their children that the path to a stable and lucrative
career meant getting a degree in finance and a job in banking. “Then all those positions disappeared. It was stunning to watch.” The idea that arts degrees are
“useless” is a fallacy, Grant adds. He points to a 2019 study suggesting parents pushed their children towards STEM degrees because they believed those careers
would pay well. In the “salary race”, it is true that the science, technology, engineering and maths graduates earn more initially. But those who study history,
English or social science degrees and are taught problem-solving, critical thinking and adaptability ultimately catch up, often surpassing their STEM
contemporaries.
</item 2>

<item 3>
A new hydrogel could help pull drinking water from the air (Science News For Students, 2023-11-03T10:30:00+00:00)
There was a problem signing you up.

More food, less water

Earth’s freshwater supply is falling due to climate change. By 2050, more than five billion people are expected to lack water at least one month per year. Some
shortages are due to warmer temperatures and less snow to feed into rivers. That puts stress on supplies of water for drinking and growing crops.

Whatever the cause, better water-slurping gels could make it easier to grow food in such water-stressed places — including those plagued by drought.

Tan’s team has developed a gel-based device called the SmartFarm. This tiny greenhouse with a moving roof grows crops without having to add water. In the
evening, the top opens. Gels inside capture water from the night air. A solar-powered motor closes the roof during the day. When warmed by the sun, the gel
releases its water. Tan’s team used the SmartFarm to grow a leafy green vegetable called Ipomoea aquatica.
</item 3>

<item 4>
Strategizing for sustainable development (Business World, 2023-11-05T11:26:10+00:00)
It will also promote a green and blue economy coupled with improved governance to guarantee long-term climate and disaster resilience.

BUILDING RESILIENCE THROUGH SUSTAINABLE DEVELOPMENT

Coming off from the pandemic and with the current global economic climate, it is opportune for the government to proactively drive for actionable policies and
programs that focus on building the resiliency of the economy through sustainable development with greater emphasis given to addressing climate change.

Navigating external and domestic economic headwinds will not be an easy feat for the administration, but the private sector will be an important catalyst for
sustainable development. With the private sector sharing industry knowledge, resources and potentially even leading certain socio-economic programs and projects
of the National Government, it is to be hoped that AmBisyon Natin 2040 of long and healthy lives for Filipinos that are strongly rooted, comfortable, and secure
will be achieved.

This article is for general information only and is not a substitute for professional advice where the facts and circumstances warrant. The views and opinions
expressed above are those of the author and do not necessarily represent the views of SGV & Co.
</item 4>

<item 5>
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
</item 5>

<item 6>
Republicans still don’t know how to talk to young voters online (TechCrunch, 2023-10-02T21:42:14+00:00)
As the 2024 election approaches, Republican candidates may again fall behind in mobilizing voters on social media platforms.

Ramaswamy is also the only Republican presidential candidate to engage with TikTok, and is one of the few in his party to even have an account. His Silicon
Valley roots as a biotech entrepreneur and millennial upbringing set him apart from the other candidates, but he faces an uphill battle in convincing Gen Z to
like him, much less show up at the polls. Though his videos receive hundreds of thousands of views, his comments are also overrun with sex jokes.

Annie Wu Henry, the digital strategist behind Fetterman’s TikTok stardom, noted that younger voters who are very online tend to value raw, unfiltered
authenticity. They don’t see that in many older politicians, and especially not in the Republican party.

“Gen Z does not put up with bullshit,” Henry said.
</item 6>

<item 7>
Cell phone shocker as 97% of kids use their device during school hours and beyond, says study (FOX News - Health, 2023-10-01T09:05:26+00:00)
CLICK HERE TO SIGN UP FOR OUR HEALTH NEWSLETTER

"Kids' brains aren’t fully developed, so they aren’t able to sniff out who is safe on the other end of the chat or the game," she said.

"Kids are coerced into sending photos of themselves, often finding themselves victims of sextortion after they share the photos," the expert warned. "This leads
to shame, despair and fear of telling their parents."

Parents should vet and monitor all content accessed by their kids, Kelman advised.

Certain types of content are more harmful than others, noted Shelley Delayne, parent education director at Pinwheel in Austin, Texas, who was also not involved
in the study.

These include "attention-mining apps," adult images and interactions, user-generated content and "invisible influences" that can impact children's worldview,
she said.

"Take it slow and give them only what they need," Delayne recommended.
</item 7>

<item 8>
‘Zoom fatigue’ is common struggle for remote workers. Here’s how to handle it, according to experts (FOX News - Health, 2023-12-01T11:25:35+00:00)
CLICK HERE TO SIGN UP FOR OUR HEALTH NEWSLETTER

"Whenever you’re able, suggest audio-only meetings that don’t require screens so people can do things they would naturally do in an in-person setting, like move
around or look out a window," she advised.

"Walking away from our screens can reduce the urge to multitask, reduce eye fatigue and increase our capacity to move around."

Turning off the self-view option can also be helpful, Corcoran said — "it can be particularly distracting and draining because we’re not used to seeing our own
images so much."

As the use of video platforms is still relatively new for many professionals, Corcoran noted that the long-term effects aren’t yet known.

CLICK HERE TO GET THE FOX NEWS APP

"That being said, we know that constant feelings of fatigue, exhaustion and physical strain or tension do correlate with negative mental health outcomes," she
said.

"It’s important to take steps to reduce Zoom fatigue before it leads to things like chronic stress or burnout."
</item 8>

<item 9>
'They seemed primed to take over': How the Great Dying doomed the 'beast tooth' and set the stage for the dawn of the dinosaurs (Live Science: The Most
Interesting Articles, 2023-10-01T08:00:25+00:00)
Is this ancient event a possible analog for a sixth, human-caused, climate-change-driven mass extinction today? In answering this question, we will at times
work our way through some details of the science, but the payoff is that we will see not just that scientists are able to unravel such mysteries, but how they
do it.

In the late Proterozoic eon, around 550 million years ago, Earth had thawed out from a series of major glaciations, perhaps even global snowball conditions. The
end of the Proterozoic marked the beginning of a brand new era — the Paleozoic, which extended from around 540 million to 251 million years ago.

The first period of the Paleozoic — the Cambrian — saw a remarkable explosion in the diversity of life, known, appropriately, as the Cambrian explosion.
</item 9>

<item 10>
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
</item 10>

<item 11>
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
</item 11>

<item 12>
India to be one of world's fastest growing economies over next decade (Zee Business, 2023-10-14T12:17:33+00:00)
Emerging market economies with large volumes of USD denominated debt are especially vulnerable as they could be caught in a vicious circle of their external
debt (in local currency terms) ballooning due to strong DXY and their servicing ability being impaired by tepid economic activity owing to high rates. Even
advanced economies have felt the heat, and the ECB etc. have maintained a hawkish narrative, Jain said.

Another developing story seems to be the greenshoots of recovery in China backed by domestic consumption in the Golden week, and tourism related to the Asian
Games. For now, these seem to buttressed on stimulus and base effects as China is now fully open.

The long-term trajectory remains to be seen. In any case, for now this has provided a floor for commodity prices, especially base metals. Fickle commodity
prices will also be victims of fresh geopolitical tensions in West Asia, which has pushed up Brent crude. Food prices could also play truant with climate change
affecting cropping area worldwide: sugar and rice prices are booming, the note said.
</item 12>

<item 13>
Can anyone survive Fortnite as a job? (Polygon, 2023-10-19T16:01:20+00:00)
Many would say the writing is on the wall for Twitch, after endless headlines about losing top talent, poor management, bad platform policies, and creator
burnout. But the idea that Twitch has lost its way after an ostensible golden era is an easy narrative that misses something much starker. If Twitch is in
trouble in 2023, it’s not because things have gotten worse. Everything you’re seeing is the natural progression of an unsustainable system. The prognosis has
always been terminal; we’ve just refused to see it because it’s been profitable.

It didn’t take long for publishers to see that Twitch could make or break a game. Around 2018, Twitch and its personalities turned Fortnite into a juggernaut so
powerful, much of the gaming industry started molding itself in its image. While an approachable aesthetic and surprising gameplay made for good viewing, what
kept Fortnite from being a mere fad was the model. Before, content expansions and adjustments could take months, if not years, to hit, and you might have to
shell out money to see any of it.
</item 13>

<item 14>
Japan’s prime minister Kishida says: ‘reassess our economy’ (Financial Times, 2023-10-01T23:01:09+00:00)
The geopolitics of US-China tensions, chip wars, decoupling and “friendshoring” seem, in particular, to be working significantly in Japan’s favour. Asia-focused
global investment is rotating out of China and into Tokyo stocks, real estate and other assets, just as large parts of corporate Japan are engaging more
actively with shareholders than at any time in the past.

China, after years of stunning growth and investor attention, is very rapidly losing that sheen. Its economy is growing more slowly and the expected
post-pandemic rebound is proving elusive. On top of that, Beijing’s policymaking — with its sudden crackdowns on entire industries, like video games and private
tutoring, has generated a series of nasty surprises — and the unshakeable fear that others could occur at any time.

“You are seeing more interest in Japan from investors, who were primarily invested in China, as China has slowed and some of its economic policies have been
confusing and opaque,” says Kirk Neureiter, president of Fidelity Management & Research Japan.
</item 14>

<item 15>
Gen Z just saw the worst war in Israel in 50 years break out all over the internet, but they were raised on 'disturbing images' (Fortune,
2023-10-10T20:17:09+00:00)
And last summer, after the Supreme Court overturned Roe v. Wade, a then-19-year-old activist raised over $2 million in abortion funds by trolling Florida Rep.
Matt Gaetz.

It remains to be seen what they will do when Gen Z comes into decision-making positions in the workplace—perhaps they’ll channel their rage and cynicism
effectively as some have already demonstrated—but Abinusawa warned that “a society where the young have little to no hope for the future is not a sustainable
one.”
</item 15>

<item 16>
La desigualdad del estrés por calor (Eos: Earth And Space Science News, 2023-09-26T12:15:35+00:00)
“Encontramos que la disparidad actual era bastante consistente entre las ciudades: en más del 90% de las ciudades que consideramos, encontramos desigualdades a
la exposición al calor relacionadas tanto en los ingresos como en la raza”, dijo TC Chakraborty, científico de la Tierra en el Laboratorio Nacional del Noroeste
Pacífico y autor principal del estudio. Este tipo de información puede ayudar a los líderes de ciudad a usar mejores medidas de las disparidades del calor, así
como proteger a las poblaciones en mayor riesgo de exposición al calor.
</item 16>

<item 17>
Hitting the Books: We are the frogs in the boiling pot, it's time we started governing like it. (Engadget, 2023-10-01T14:30:34+00:00)
A number of works outline the contours and dynamics of the current media ecology and what it does — Siva Vaidhyanathan’s Antisocial Media, Safiya U. Noble’s
Algorithms of Oppression, Geert Lovink’s Sad by Design, Shoshana Zuboff’s Surveillance Capitalism, Richard Seymour’s The Twittering Machine, Tim Hwang’s
Subprime Attention Crisis, Tressie McMillan Cottom’s writing on how to understand the social relations of Internet technologies through racial capitalism, and
many more. At the same time, there’s reasonable counter-discussion about how many of our problems can really be laid at the feet of social media. The research
on the impacts of social media on political dysfunction, mental health, and society writ large does not paint a neat portrait.
</item 17>

<item 18>
The shipping industry’s boom-and-bust cycle is so severe carriers face going from bumper profits to losing money in the space of a few years: 'I'm certainly
concerned' (Fortune, 2023-11-12T17:51:37+00:00)
Booms-turned-busts have been more abrupt and sensational, but rarely has an established industry so tied to the global economy lurched from historic profits to
below break-even levels more directly than the shipping lines that move 80% of the world’s merchandise trade have this year. After Covid’s massive demand shock,
the culprit now is too much supply.

“I’m certainly concerned about the next 24 to 36 months,” Rolf Habben Jansen, chief executive officer of Hamburg-based Hapag-Lloyd AG, said in an interview last
week. “We are going to see a downturn.”

Consider the tougher times facing A.P. Moller-Maersk A/S, the largest publicly traded container line. According to Bloomberg Intelligence credit analyst
Stephane Kovatchev, the Copenhagen-based company’s free cash flow, which reached $27 billion last year, may drop about 80% this year and could turn negative in
2024.
</item 18>

<item 19>
Hitting the Books: We are the frogs in the boiling pot, it's time we started governing like it. (Engadget, 2023-10-01T14:30:34+00:00)
To understand the dynamic, we need to take a closer look at the concept of energy democracy, as generally understood by the climate movement, and its tenets:
renewable, small-scale systems, and community control. The bitter irony of the current moment is that it’s not just rising authoritarianism that is blocking us
from good futures. It’s also our narrow and warped conceptions of democracy that are trapping us.

This article contains affilate links; if you click such a link and make a purchase, we may earn a commission.
</item 19>

<item 20>
Consistent policy is key to unlocking the climate tech boom, but the UK’s U-turn isn’t helping (TechCrunch, 2023-10-13T17:00:20+00:00)
When British prime minister Rishi Sunak appeared in front of the hastily assembled press on September 20, the letter-crammed slogan on his lectern caused the
country to squint: “Long-term decisions for a brighter future,” it read.

We now know, of course, there was little in the speech that followed that brought hope. Certainly not concerning the technological fight for our future climate.

Not that long ago, the UK seemed a rather brighter beacon in the industrial transition toward reversing the global climate breakdown. The countrywide goals were
laid out. COP26 at least offered a forum and a spotlight. London has made strides in establishing itself as a hub for green tech startups. On the narrow but
viable path toward net zero, leaders were at least taking the right steps.

Then came the nadir of the last few weeks.
</item 20>

<item 21>
Republicans still don’t know how to talk to young voters online (TechCrunch, 2023-10-02T21:42:14+00:00)
Neither is recycling press releases as posts. To keep up with the evolving culture, candidates are expected to be content creators as much as they are
politicians, regardless of the social media platform they’re using. Authenticity is currency online, even if it’s manufactured by a team of strategists.
Candidates don’t need to have the innate knack for posting for successful campaigns, Riedl said, as long as they hire someone who does.

Gen Z voters are particularly resistant to flagrant pandering, and quick to shut down any forced pop culture reference as cringe. Cringe exists across party
lines — Hillary Clinton’s “Pokémon Go to the polls” still haunts the internet — but candidates don’t need to rely on youth culture to build followings.

Memeing throughout his campaign worked for Fetterman, Henry said, because that dry humor aligns with his background as “a guy from rugged Pennsylvania” who
“doesn’t try to act cool.”
</item 21>

<item 22>
Hitting the Books: We are the frogs in the boiling pot, it's time we started governing like it. (Engadget, 2023-10-01T14:30:34+00:00)
Authoritarians know this, and this is why they have troll farms that can manipulate the range of solutions and the sentiments about them.

The Internet as we experience it represents a central obstacle to climate action, through several mechanisms. Promotion of false information about climate
change is only one of them. There’s general political polarization, which inhibits the coalitions we need to build to realize clean energy, as well as creates
paralyzing infighting within the climate movement about strategies, which the platforms benefit from. There’s networked opposition to the infrastructure we need
for the energy transition. There’s the constant distraction from the climate crisis, in the form of the churning scandals of the day, in an attention economy
where all topics compete for mental energy. And there’s the drain of time and attention spent on these platforms rather than in real-world actions.

Any of these areas are worth spending time on, but this essay focuses on how the contemporary media ecology interferes with climate strategy and infrastructure
in particular.
</item 22>

<item 23>
Republicans still don’t know how to talk to young voters online (TechCrunch, 2023-10-02T21:42:14+00:00)
The attorney general’s press secretary blamed the site’s downfall on activists “hacking the system.”

The presidential election is more than a year away, but it may be too late for Ramaswamy to make any headway on TikTok, where the platform’s young users still
don’t take him seriously. He recently posted a video about getting ready for the next Republican debate, and was hit with yet another wall of edging comments.

Even if candidates like Ramaswamy did everything right — like having a platform that didn’t alienate young voters and working with creators with more favorable
reputations — they’d still represent a party that many Gen Z and millennial voters aren’t aligned with.

“It’s really hard to be effective with a generation when a lot of your policy is attacking them,” Henry said. “If all of your policy is highly unfavorable for
that generation, that’s a hard sell in itself, even if you’re an effective communicator with all the strategy in the world, to sell someone something they don’t
want.”
</item 23>

<item 24>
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
</item 24>

<item 25>
Fast fashion retailer ASOS struggles to engage consumers as company losses balloon (The Independent - Life and Style, 2023-11-01T15:36:20+00:00)
In July and August, the retailer said it was hit by wet during the summer months, forcing the retailer to cut its stock by 30 per cent.

Some experts now say that the holes within ASOS’s business model are becoming apparent. Rick Smith, Managing Director of business recovery firm Forbes Burton
tells The Independent that ASOS’s business model of allowing large numbers of free returns makes the company susceptible to financial losses during challenging
economic conditions.

“The buying culture within their target demographic sees several items returned for each order placed, which can make for slim profit margins,” Smith explains.
“ASOS has enjoyed a stratospheric rise since their inception, but have perhaps reached their ceiling now and need to cut their cloth accordingly, especially
given the amount of economic headwinds [such as as the cost of living crisis] in play at the moment.”

The buying habits of consumers have also shifted in the 23 years since ASOS launched. Smith says that sifting through hundreds of products has become a
painstaking and often unenjoyable task for its customers.
</item 25>

<item 26>
ASX set to open lower as Wall Street closes September with more losses (The Sydney Morning Herald, 2023-10-01T18:19:08+00:00)
Friday’s economic data shows that not only was inflation a touch cooler than expected in August, so was growth in spending by US consumers. That can be a
positive for inflation because it means not as many dollars are pouring into purchases. That in turn could give companies less encouragement to try to raise
prices further. But it may also dent what’s been a big driver keeping the US economy out of a recession.

“It came to a boil during a hot summer, and the temperature is really starting to come down,” said Brian Jacobsen, chief economist at Annex Wealth Management,
of spending growth by US consumers. “Higher energy prices, student loan debt repayments and real disposable incomes that have been on a declining trajectory
since June doesn’t bode well.” Oil prices have jumped to their highest level in more than a year, which is pressuring the economy by raising fuel costs for
everyone. A barrel of US crude sank 92¢ Friday to settle at $US90.79, but it’s still up sharply from $US70 in June.
</item 26>

<item 27>
'We know far more about the deep ocean than the moon or Mars,' says explorer Jon Copley (Live Science: The Most Interesting Articles, 2023-09-28T11:01:16+00:00)
SP: Some of the chapters focus on dispelling misconceptions people might have about what's down there in the ocean. What, to your mind, is the biggest, most
pervasive myth about the deep sea?

JC: It's the idea that we know almost nothing about it. There's this very popular idea that we know more about the moon or Mars than the deep ocean. That's only
really true for one very specific aspect of knowledge — having a detailed map of the terrain of its solid surface — because the moon and Mars are not covered in
seawater, which blocks radar and means we have to use sonar in the deep ocean. Apart from that, we know far more about the deep ocean than those other places.

SP: The deep sea has attracted a lot of attention recently in the advent of deep sea mining . How worried are you about that?
</item 27>

<item 28>
The people who ruined the internet (The Verge, 2023-11-01T13:00:00+00:00)
Some people consider EEAT part of what’s making results better than ever. Others see it as a form of censorship, disproportionately affecting right-wing
perspectives. Not every search query takes EEAT into account; Google has described heightened concern over sites that could impact safety, happiness, and the
ability to be an informed citizen. But the point that really hit me was that for certain kinds of information, Google had undone one of the fundamental elements
of what had made its results so appealing from the start. Now, instead of wild-west crowdsourcing, search was often reinforcing institutional authority.

You can’t just be the most powerful observer in the world for two decades and not deeply warp what you are looking at

This felt complicated at best. When it comes to health and wellness, for example, quackery is often in the eye of the beholder. Everyone knows someone who has
struggled with the limits of Western medicine. So much of the original draw of the internet was the opportunity for outlier voices to be heard alongside
established experts and elites.
</item 28>

<item 29>
Gen Z just saw the worst war in Israel in 50 years break out all over the internet, but they were raised on 'disturbing images' (Fortune,
2023-10-10T20:17:09+00:00)
Everything about their behavior communicates that Gen Z is just not okay with it. This ranges from their widespread, hell-bent determination to find purpose in
work and pushing their employers to have a social conscience, to a sense of despair over their own and the world’s future finances. They have largely given up
on saving money and instead dish out for little “treats” as a way to cope with the larger absurdity of 21st-century life.

Consider the lifetime that was three years ago, as Gen Z emerged into young adulthood, when online videos of the murder of George Floyd shook the country in May
2020, resulting in a summer of violent Black Lives Matter protests and riots. A year later, people watched as armed right-wing extremists stormed the Capitol on
Jan. 6, 2021, following the election defeat of former President Donald Trump.
</item 29>

<item 30>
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
</item 30>

<item 31>
Patterns of Surface Warming Matter for Climate Sensitivity (Eos: Earth And Space Science News, 2023-10-31T12:03:09+00:00)
Importantly, the measurement and magnitude of the observed pattern effect are still debated and uncertain. The current best estimate is that the radiative
feedback or damping under idealized, long-term carbon dioxide forcing is 0.5 ± 0.5 watt per square meter per kelvin weaker than the radiative feedback seen
since the late 1800s [Andrews et al., 2022]; 0.5 watt per square meter per kelvin is similar in magnitude to the single radiative feedbacks that the pattern
effect modifies. The wide range of uncertainty opens two contrasting possibilities: The pattern effect might have acted to retard global warming fairly
strongly—in other words, mean global warming might have been much higher by now if the recent surface warming had come about in a different spatial pattern.
This possibility implies that the pattern effect has the potential to influence future near-term warming rates strongly as the surface warming pattern evolves.
</item 31>

<item 32>
La desigualdad del estrés por calor (Eos: Earth And Space Science News, 2023-09-26T12:15:35+00:00)
Crédito: TC Chakraborty/PNNL

Un mapa de 1938 de Brooklyn, Nueva York, del Home Owners’ Loan Corporation muestra vecindarios codificados por colores según el valor del préstamo. Las áreas en
rojo (barrios marginalizados) indican áreas donde los bancos y otros prestamistas generalmente consideraban que los residentes no eran dignos de ser incluidos
en los programas de préstamos y propiedad de vivienda. Los barrios marginalizados tenían un número desproporcionado de residentes negros. Crédito: Corporación
de Préstamos para Propietarios de Vivienda, Dominio Público

Los investigadores compararon estos hallazgos con datos históricos de 177 ciudades para observar más a fondo esta disparidad de ingresos y raza a través del
tiempo.
</item 32>

<item 33>
Cavefish provide clues to the keto diet’s effect on autism-like behavior (Advanced Science News, 2023-11-01T08:00:00+00:00)
But experiments published in BMC Biology with the Mexican cavefish, Astyanax mexicanus, may help reveal the link between diet and the brain.

Cavefish, an unexpected research model

For Masato Yoshizawa, geneticist and neuroscientist at the School of Life Sciences at The University of Hawai‘i Mānoa, the cavefish is a fascinating model
system. While these fish have unique adaptions for the harsh, lightless living conditions of limestone caves in northern Mexico — such as the loss of their eyes
— they also share several basic features with vertebrates, making experimental results with these fish applicable to other species. These features include the
brain region involved in memory and emotion, as well as many genes and the signalling pathways used to control them.

Humans and other vertebrates have more complexity in these systems, and experiments with the cavefish offer a way to strip it away to investigate fundamental
questions of biology. While working with cavefish, Yoshizawa noticed similarities in their behavior and that of patients with autism.
</item 33>

<item 34>
Founders, are events useful? (TechCrunch, 2023-10-13T19:05:37+00:00)
It is aiming to help any software play nice with ChatGPT and other LLM ecosystems.

What big eyes you have: Adobe continues to push for easier image editing, showing off its Project Stardust as a sneak preview of its next-gen AI photo editing
engine.

Holding back the tide: Creatives across industries are strategizing in a campaign that targets potential corporate abuse of AI technology. The conglomeration is
realistic about the ways that musicians and some other creatives could benefit on an individual level from automating parts of their work. The goal is that AI
tools “become ways for individual humans to make more money, work less, and compete with the corporations that exploit them.”

Tech you can touch

A while back I argued that Apple’s new AR headset is a game-changer for startups. It seems that’s likely the case at the high end. But more in the realm of
affordability, Meta Quest 3 takes a step closer to mainstream AR/VR, Brian reports.
</item 34>

<item 35>
See stunning images of STEVE and auroras from this weekend's powerful solar storm (Live Science: The Most Interesting Articles, 2023-11-09T14:51:14+00:00)
Wonder if the changing magnetic field of Earth and growing equatorial #auroral shows are playing a role here?" Skov wrote.

At a loss for words: #Aurora is gracing the skies over Greece. Even though this #solarstorm peaked at a G3, such a view is indeed special. Wonder if the
changing magnetic field of Earth and growing equatorial #auroral shows are playing a role here? https://t.co/eRA9wwlcEhNovember 6, 2023 See more

Auroras were even reported in Turkey.
</item 35>

<item 36>
Patterns of Surface Warming Matter for Climate Sensitivity (Eos: Earth And Space Science News, 2023-10-31T12:03:09+00:00)
Strong warming in regions of deep convection such as the western Pacific is communicated throughout the troposphere and leads to strong warming aloft, enhancing
radiative emission to space. In contrast, parts of the eastern Pacific have cooled. Warming aloft and cooling at the surface enhance the lower tropospheric
inversion strengths in the eastern Pacific and promote extensive shallow cloud cover that reflects solar radiation and keeps Earth relatively cool. At right is
a typical representation of climate change simulated with coupled climate models, which create their own surface warming pattern that differs from the observed
one. In coupled model simulations, warming aloft is less pronounced, and relative to the observed case, the lower tropospheric inversion strength is decreased,
and cloud cover is reduced through time. Both factors lead to less efficient cooling near Earth’s surface in models than in nature.

Feedbacks involving clouds and the atmospheric temperature structure are most sensitive to spatial differences in warming.
</item 36>

<item 37>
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
</item 37>

<item 38>
Gen Z just saw the worst war in Israel in 50 years break out all over the internet, but they were raised on 'disturbing images' (Fortune,
2023-10-10T20:17:09+00:00)
6, 2021, following the election defeat of former President Donald Trump. Then there are school shootings, which have only increased in frequency since Columbine
in 1999, with more students documenting the terror on their phones and sharing it online. One of them was the Parkland shooting of 2018, which tragically
created the first spokespeople of the post-millennial generation.

Gen Z’s mental health

Gen Z has the worst reported mental health of any generation—45% of young people report having “excellent” or “very good” mental health, according to a 2018
report by the American Psychological Association.

One of the major sources of Gen Z’s distress, of course, is climate change. Nearly seven in 10 Gen Zers say they experience anxiety when viewing climate change
content on social media, according to a 2021 Pew Research report.
</item 38>

<item 39>
Patterns of Surface Warming Matter for Climate Sensitivity (Eos: Earth And Space Science News, 2023-10-31T12:03:09+00:00)
The other end of the uncertainty range implies that the pattern effect might have been negligible over the past century and that it might apply only over
shorter timescales or in drastically different climate states.

Difficulty in quantifying the pattern effect stems from uncertainties in observed surface temperature trends, the magnitude of ocean heat uptake, and the short
observational record of Earth’s energy budget. Our incomplete quantitative understanding of how clouds react to their environment and how these dependences are
represented in the highly parameterized climate models further limits our ability to quantify the full range of the possible and recently realized pattern
effect.

Pressing, fundamental questions for climate dynamics concern how surface temperature patterns come about, how Earth’s radiation budget depends on the details of
the surface temperature patterns, and the extent to which the two depend on each other.
</item 39>

<item 40>
'They seemed primed to take over': How the Great Dying doomed the 'beast tooth' and set the stage for the dawn of the dinosaurs (Live Science: The Most
Interesting Articles, 2023-10-01T08:00:25+00:00)
Some researchers even argue for a possible "bottleneck" effect, where the few life-forms that survived the Neoproterozoic ice ages (Snowball Earth or not) were
able to rapidly fill emerging niches as Earth thawed.

Related: 'Once again, innovation and proliferation ended with catastrophe': The environmental disaster of plants taking over the world

A major glacial event occurred at the end of the following period of the Paleozoic, the Ordovician, around 450 million years ago, as chemical weathering
outpaced the volcanic emissions of gas and atmospheric CO2 levels dropped. The resulting cooling caused a buildup in ice mass on the large South Pole–centered
supercontinent of Gondwana. Sea levels dropped. Much of the coastal habitat that had been home to primitive mollusks and crustaceans disappeared. Some of the
creatures scraped by, but about half of all existing genuses perished.
</item 40>

<item 41>
Patterns of Surface Warming Matter for Climate Sensitivity (Eos: Earth And Space Science News, 2023-10-31T12:03:09+00:00)
Gregory, J. M., et al. (2004), A new method for diagnosing radiative forcing and climate sensitivity, Geophys. Res. Lett., 31, L03205,
https://doi.org/10.1029/2003GL018747.

Gregory, J. M., et al. (2020), How accurately can the climate sensitivity to CO 2 be estimated from historical climate change?, Clim. Dyn., 54, 129–157,
https://doi.org/10.1007/s00382-019-04991-y.

Lin, Y., et al. (2021), The dominant contribution of Southern Ocean heat uptake to time-evolving radiative feedback in CESM, Geophys. Res. Lett., 48,
e2021GL093302, https://doi.org/10.1029/2021GL093302.

Rugenstein, M., et al.
</item 41>

<item 42>
Cell phone shocker as 97% of kids use their device during school hours and beyond, says study (FOX News - Health, 2023-10-01T09:05:26+00:00)
Of the 85 participants under age 13, 68% used social media and had at least one app rated "teen" or higher – allowing access to "age-inappropriate experiences,"
the study suggested.

TikTok was the most popular app used by kids aged 11 and 12, while nearly half (45%) of participants used apps with mature or adult-only ratings, such as porn
sites, fantasy sports and betting apps, according to the study findings.

UNDERAGE DRINKING DANGERS: THESE ARE THE STATES WITH THE HIGHEST RATES OF TEEN ALCOHOL USE, STUDY FINDS

More than two-thirds of all participants admitted they sometimes or often find managing their use of technology difficult — or that they use it to escape
"sorrow" or "negative feelings."

They also said they've missed sleep due to being on their phones at night.

"People feel good and are enhanced by interactions with others … Those feelings cannot be replicated by connecting through a phone."
</item 42>

<item 43>
La desigualdad del estrés por calor (Eos: Earth And Space Science News, 2023-09-26T12:15:35+00:00)
Any reuse without express permission from the copyright owner is prohibited.
</item 43>

<item 44>
Patterns of Surface Warming Matter for Climate Sensitivity (Eos: Earth And Space Science News, 2023-10-31T12:03:09+00:00)
Early in the 2010s, a substantial discrepancy was noted between estimates of climate sensitivity derived from climate models and estimates based on the observed
warming record and radiative balance, the balance between incoming and reflected solar radiation and outgoing terrestrial radiation. Estimates based on observed
warming pointed to much lower values than those derived from models. A key breakthrough toward solving this conundrum has been the recognition of the pattern
effect, the process whereby climate sensitivity depends on the geographic pattern of surface warming. This advance was rated as one of the most promising
avenues for further constraining climate sensitivity in the future [Forster et al., 2021].

Forcing, Feedbacks, and Climate Sweet Spots

Adding greenhouse gases to Earth’s atmosphere leads to a global energy surplus (less terrestrial radiation escapes to space), referred to as forcing. To restore
the energy balance, the planet must warm.
</item 44>

<item 45>
CEO David Baszucki’s mission to make Roblox a billion-player platform (The Verge, 2023-10-12T14:01:00+00:00)
Clay Christensen has this concept of jobs to be done. Who are they firing? What jobs are they firing in order to be on Roblox?

I asked this from the point of view of a parent of three kids, the middle of whom — for all intents and purposes, it’s crack when it comes to Roblox. It’s
highly, highly regulated by her parents.

AH: Yeah, how dystopian is this going to be?

DB: Yeah. We’re actually very optimistic. And I think we’re optimistic because, in the specter of social media, there’s a wide range of things that people do on
social media. Some consume a lot of short video content and trigger dopamine. Some are “compare my life with your life and accelerate FOMO.” Some are hopefully
similar to the feeling of, “Well, my kid’s on the phone with their friends. They’re connecting, inventing, hanging out.”
</item 45>

<item 46>
Fast fashion retailer ASOS struggles to engage consumers as company losses balloon (The Independent - Life and Style, 2023-11-01T15:36:20+00:00)
“Once large online retailers get to a certain size, it can become laborious for customers to scour their whole catalogue,” Smith explains. “The online fashion
landscape is evolving now to a point that customers are looking for a more tailored service from websites.”

With the rise of shopping on social media, too, young people are increasingly buying individual items from retailers on Instagram and TikTok or instead shopping
directly from the brands that ASOS stocks, such as Pull and Bear, Stüssy and Bershka, which all have their own websites.

ASOS distribution centre near Barnsley, South Yorkshire. (PA)

“ASOS’s busy 20-something [target] market doesn’t necessarily have the time to sift through dozens of item pages,” adds Smith. “So curated collections and
recommendations based on user input may be one of the changes they eventually look at.”
</item 46>

<item 47>
Patterns of Surface Warming Matter for Climate Sensitivity (Eos: Earth And Space Science News, 2023-10-31T12:03:09+00:00)
Res. Atmos., 127, e2022JD036675, https://doi.org/10.1029/2022JD036675.

Bloch-Johnson, J., et al. (2021), Climate sensitivity increases under higher CO 2 levels due to feedback temperature dependence, Geophys. Res. Lett., 48,
e2020GL089074, https://doi.org/10.1029/2020GL089074.

Forster, P., et al. (2021), The Earth’s energy budget, climate feedbacks, and climate sensitivity, in Climate Change 2021: The Physical Science Basis. Working
Group I Contribution to the Sixth Assessment Report of the Intergovernmental Panel on Climate Change, edited by V. Masson-Delmotte et al., pp. 923–1,054,
Cambridge Univ. Press, New York, https://doi.org/10.1017/9781009157896.009.
</item 47>

<item 48>
The shipping industry’s boom-and-bust cycle is so severe carriers face going from bumper profits to losing money in the space of a few years: 'I'm certainly
concerned' (Fortune, 2023-11-12T17:51:37+00:00)
That may weigh on the company’s bonds, he wrote in a research note on Friday.

Read More: Maersk Slumps After Forecasting Weak Global Trade Until 2026

Over the past 10 days, Maersk, Hapag-Lloyd and closely held CMA CGM SA of France — all top-five players that together control about one-third of the world’s
container capacity — said they’re cutting costs as some fear the slump will last at least through 2024.

Some executives are urging against price wars, which contributed to a wave of consolidation and at least one major bankruptcy in the years leading up to the
pandemic.

“Each actor will have to be responsible to ensure that the market remains reasonable amid rates that are relatively low,” CMA CGM Chief Financial Officer Ramon
Fernandez told reporters Friday. “Price wars after a while hurt not only those who start them but everyone.”
</item 48>

<item 49>
A scientist reckons with climate grief (Yahoo News, 2023-12-24T13:06:02+00:00)
He’s trying to build a gift economy in Belfast, in which neighbors share resources and services with no expectation of repayment. “I’m trying to role-model
post-petrol,” Hughes said. (Evan Bush / NBC News)

Kalmus, now a married father of two teenagers, is introspective, earnest and narrowly focused on climate change in both his personal and professional life. Tall
with an athletic build, a neat beard and a tangle of messy hair that has a skunklike streak of white, he can sometimes come off like an overgrown teenager: He’s
the smartest person in the room, brimming with idealism and still indignant — with a zeal many adults can no longer muster — about how life’s most annoying
systems work (like the U.S. medical system, a symptom of what he calls the “capitalist death cult”).

The changes he made weren’t enough. Kalmus wrote a book on climate change and chained himself to a Chase bank in protest of fossil fuel financing. Twice, he’s
been arrested during climate protests.
</item 49>

<item 50>
Hitting the Books: We are the frogs in the boiling pot, it's time we started governing like it. (Engadget, 2023-10-01T14:30:34+00:00)
What comes to mind? If you recombine the familiar characters from these stories, perhaps it looks like climate activists using the capabilities of the Internet
to further both networked protest and energy democracy. In particular, advocacy for a version of “energy democracy” that looks like wind, water, and solar;
decentralized systems; and local community control of energy.

In this essay, I would like to suggest that this is not actually where the three forces of rising authoritarianism x climate change x tech platforms domination
leads. Rather, the political economy of online media has boxed us into a social landscape wherein both the political consensus and the infrastructure we need
for the energy transition is impossible to build. The current configuration of the Internet is a key obstacle to climate action.

The possibilities of climate action exist within a media ecosystem that has monetized our attention and that profits from our hate and division. Algorithms that
reap advertising profits from maximizing time-on-site have figured out that what keeps us clicking is anger.
</item 50>

<item 51>
Economists, central bankers are rethinking the quantitative easing strategy that saved the world but created bubbles and distortions (Fortune,
2023-10-22T15:26:11+00:00)
After the most aggressive monetary-tightening campaign in four decades, academics and economic practitioners are running autopsies on what could have prevented
the cost-of-living crisis and how to ensure the same mistakes won’t be repeated.

Markets have scrambled to price in high-for-longer interest rates, with a new war in the Middle East adding yet more risk to an already uncertain outlook
confronting central bankers as they gather for their penultimate meetings of a tumultuous year.

The policy navel-gazing is centering around three debates. How much flexibility central banks can allow in reaching their inflation targets, the effectiveness
of asset purchases in the policy mix, and the merits of monetary and fiscal coordination.

Bloomberg surveyed economists from around the world to gather views on those three debates. Their verdict: Central banks won’t break their economies in a rush
to hit inflation targets, QE will be used more sparingly in the future, and fiscal policy risks countering the work of monetary authorities.
</item 51>

<item 52>
La desigualdad del estrés por calor (Eos: Earth And Space Science News, 2023-09-26T12:15:35+00:00)
El peligro del calor implacable

Las islas de calor urbano, zonas calientes de la ciudad donde el asfalto, alta densidad de edificios e infraestructura causan que la temperatura aumente más que
en las áreas circundantes, albergan millones de personas que no son capaces de escapar de los efectos del implacable calor del verano.

La exposición crónica al calor excesivo tiene un impacto en la salud cardiovascular, respiratoria y mental.

“Las personas que viven en zonas urbanas suelen caminar para hacer sus tareas diarias. Una de las ventajas de vivir en una ciudad es que las cosas están cerca y
puedes utilizar el transporte público, pero eso también significa que tienes que pasar más tiempo al aire libre”, dijo Neelima Tummala, médico y co-directora
del Instituto de Salud Ambiental en la Universidad George Washington, quien no estuvo involucrada en el estudio.
</item 52>

<item 53>
New ultrathin materials can pull climate-warming CO2 from the air (Science News For Students, 2023-12-15T11:30:00+00:00)
This is another in our series of stories identifying new technologies and actions that can slow climate change, reduce its impacts or help communities cope with
a rapidly changing world.

One up-and-coming class of tiny materials could help solve the huge problem of climate change. How? By catching climate-warming carbon dioxide out of the air.

The nano-scale materials are called MXenes (MAX-eenz). Their name comes from their structure, which is made up of alternating layers of M and X atoms. “M”
layers consist of some transition metal. (Those atoms are bulky and can shed a variable number of electrons.) “X” layers contain atoms of another element, such
as carbon or nitrogen.

A single MXene sheet contains a few of these alternating M and X layers chemically bound to each other. It may look like MXM or MXMXM. Each sheet is typically
only about 1 nanometer thick. For comparison, a sheet of paper is 100,000 times thicker.
</item 53>

<item 54>
Can anyone survive Fortnite as a job? (Polygon, 2023-10-19T16:01:20+00:00)
While the playing habits of a Twitch streamer don’t represent the average player by any means, content creators certainly shape public opinion about games.

“Negative sentiment is very profitable,” says the AAA game developer, who noted that social media platforms are built to highlight popular — and sometimes
caustic — content. This dynamic sets up an inherent tension between game developers and hardcore players like Twitch streamers, who are not the main audience of
most games but are often some of the most visible players.

“I don’t at all think that streamers are embodying some typical player behaviors, like ‘Brandon,’” the developer continues, posing a name for an imaginary
everyday consumer. “There’s definitely a model of consumers nowadays who probably parrot those sentiments. They did not arrive at those conclusions themselves.”

“There is inherently [a] vicious and negative cycle for everyone involved, for how live service interacts with Twitch as a medium”

The misinformation will vary, but Twitch both shapes that discourse while also becoming the very metric that people use to make sense of a game’s situation.
</item 54>

<item 55>
Hitting the Books: We are the frogs in the boiling pot, it's time we started governing like it. (Engadget, 2023-10-01T14:30:34+00:00)
What if the Internet actually has connected us, more deeply than we normally give it credit for? What if the we’re-all-connected-ness imagined in the latter
half of the twentieth century is in fact showing up, but manifesting late, and not at all like we thought? We really are connected — but our global body is
neither a psychedelic collective consciousness nor a infrastructure for data transmission comprising information packets and code. It seems that we’ve made a
collective brain that doesn’t act much like a computer at all. It runs on data, code, binary digits — but it acts emotionally, irrationally, in a
fight-or-flight way, and without consciousness. It’s an entity that operates as an emotional toddler, rather than with the neat computational sensing capacity
that stock graphics of “the Internet” convey. Thinking of it as data or information is the same as thinking that a network of cells is a person.
</item 55>

<item 56>
Bringing aqueous rechargeable zinc iodine batteries to the mainstream energy market (Advanced Science News, 2023-09-26T11:50:40+00:00)
This will include optimizing the production process of hydrogels as well as sourcing affordable raw materials and minimizing waste generated during the
manufacturing of these materials.

“Ensuring the safety and reliability of hydrogel-based batteries is also necessary,” Fan concluded. “Rigorous testing and evaluation of the potential
environmental impact of hydrogel electrolytes, from raw material extraction to disposal, are vital to meeting sustainability goals and gaining public trust.”

Reference: Peihua Yang, Hong Jin Fan, et al., Hetero-Polyionic Hydrogels Enable Dendrites-Free Aqueous Zn-I2 Batteries with Fast Kinetics, Advanced Materials,
(2023). DOI: 10.1002/adma.202306531

Feature image credit: danilo.alvesd on Unsplash
</item 56>

<item 57>
Patterns of Surface Warming Matter for Climate Sensitivity (Eos: Earth And Space Science News, 2023-10-31T12:03:09+00:00)
One of the grand challenges in climate science is to reduce uncertainty in estimates of climate sensitivity, which quantifies how much Earth’s surface warms in
response to a doubling of carbon dioxide relative to preindustrial levels. This uncertainty is large because climate sensitivity aggregates myriad processes,
from microscale aerosol-cloud interactions to planetary-scale atmospheric and ocean circulations, into one number. Clouds, which are notoriously difficult to
measure and simulate, are the main driver of the uncertainty.

Various lines of evidence are used to estimate climate sensitivity, including climate model simulations of varying complexity, observations over the past
century, proxies that measure climate change in the distant past, and theory. The likely range of estimates of climate sensitivity was stubbornly constant at a
distressingly imprecise 1.5–4.5 K for several decades, but the research community’s efforts have recently chipped away at this range (Figure 1).
</item 57>

<item 58>
Israel's blockade of Gaza means that a region the size of Philadelphia faces a real risk of starvation, says Peace Studies scholar (Fortune,
2023-10-13T19:50:48+00:00)
About 64% of people in Gaza are considered food insecure, meaning they do not have reliable access to sufficient amounts of food.

Food as a percentage of Gaza’s total imports has skyrocketed by 50% since 2005, when Israel first imposed a temporary blockade. And the amount of food the West
Bank and Gaza actually produce has tumbled by 30% since then.

It is hard for Gaza to produce food within its own borders. One factor is that Israeli airstrikes hit Gaza’s only power generation plant and main sewage
treatment plant in 2008 and again in 2018. These attacks resulted in the spread of sewage waste on land and in the water, destroying farmlands and food crops
and threatening fish stocks in the ocean as well.

The UN’s big role in Gaza

Gaza’s weak economy and isolation because of the blockade mean that it relies heavily on international aid organizations to provide basic services to residents.
</item 58>

<item 59>
La desigualdad del estrés por calor (Eos: Earth And Space Science News, 2023-09-26T12:15:35+00:00)
La correlación de los índices de calor mapeados con los datos del censo reveló que los vecindarios de bajos ingresos y los residentes de color experimentaron
temperaturas más altas y mayor humedad, lo que en conjunto amplifica el estrés por calor. Las zonas censales con mayores ingresos sufrieron menos estrés por
calor. El estrés por calor también fue generalmente mayor en las zonas con un mayor porcentaje de residentes negros y afroamericanos.

Áreas censales de Baltimore coloreadas según el índice de calor y el porcentaje de residentes negros. Una comparación indica que donde una mayor proporción de
residentes son negros, el estrés por calor es mayor.
</item 59>

<item 60>
Hitting the Books: We are the frogs in the boiling pot, it's time we started governing like it. (Engadget, 2023-10-01T14:30:34+00:00)
Climate change isn't going away, and it isn't going to get any better — at least if we keep legislating as we have been. In Democracy in a Hotter Time: Climate
Change and Democratic Transformation, a multidisciplinary collection of subject matter experts discuss the increasingly intertwined fates of American ecology
and democracy, arguing that only by strengthening our existing institutions will we be able to weather the oncoming "long emergency."

In the excerpt below, contributing author and Assistant Professor of Environment and Sustainability at the University at Buffalo, Holly Jean Buck, explores how
accelerating climate change, the modern internet and authoritarianism's recent renaissance are influencing and amplifying one another's negative impacts, to the
detriment of us all.

MIT Press

Excerpted from Democracy in a Hotter Time: Climate Change and Democratic Transformation, edited by David W. Orr. Published by MIT Press. Copyright © 2023. All
rights reserved.
</item 60>

<item 61>
The housing winter arrives early as existing home sales crash to Great Recession levels and the long-feared ‘deep freeze’ sets in (Fortune,
2023-10-20T20:30:29+00:00)
But this isn’t like 2008 or 2010 again. It’s time for a 1980s history lesson.

Back to the 1980s future

The housing market today isn’t identical to that of the ‘80s, but it’s pretty close. In a lot of ways, millennials are being forced to follow the housing
journey of their boomer parents as they face a frozen, unaffordable market with rising interest rates, as noted recently by both BofA Research economist Jeseo
Park and by First American chief economist Mark Fleming.

Essentially, millennials are a giant generation all collectively coming of homebuying age nearly simultaneously—just like their boomer parents in the 1980s.
They’re the “biggest share of the “homebuying pie,” as Redfin puts it, purchasing about 60% of homes bought with mortgages during the past few years.
</item 61>

<item 62>
The shipping industry’s boom-and-bust cycle is so severe carriers face going from bumper profits to losing money in the space of a few years: 'I'm certainly
concerned' (Fortune, 2023-11-12T17:51:37+00:00)
Transiting the Suez Canal from Asia next year, for instance, will be 15% costlier, the waterway’s authority said in mid-October without explanation. On the
other main trade route, ships passing through the drought-stricken Panama Canal are facing long waits, surcharges, and time- and fuel-consuming detours around
South America to avoid the delays.

Those costs are small compared with the $1 trillion in investment the industry faces in the coming decades to decarbonize — a shift that will require engines
that run on cleaner-burning fuels and new infrastructure to produce, store and transport the alternative fuels.

The big European carriers have issued estimates for the surcharges that’ll take effect with shipping’s upcoming entry into the European Union’s Emissions
Trading System in January.

At CMA CGM, one of the strategies to cushion the peaks and valleys of shipping is to diversify.
</item 62>

<item 63>
Buckle up for more ‘turbulence’ in the housing market, BofA says—it’s a housing recession, 1980s style (Fortune, 2023-10-06T20:05:26+00:00)
This can help the housing market retain some of its momentum without falling apart.”

Bank of America economists believe that low inventory of existing homes for sale combined with solid home sales to millennials could help put a “floor beneath
home prices,” but that doesn’t mean there won’t be some near-term pain due to higher mortgage rates.

“With rates likely staying higher for longer, we are cautious of potential turbulence ahead,” the group warned. Bank of America has previously forecast 0% home
price growth and falling home sales for the full year 2023, but it didn’t offer a new prediction in its latest note.

Eventually, as inflation fades leading the Fed to cut interest rates, housing affordability will improve. “At that stage, we should see a more stable and
healthy housing market,” Park and her team wrote. “Until then, hang tight, it may be a bumpy ride.”

This article has been updated to correct a mistaken term used to refer to Jeseo Park.
</item 63>

<item 64>
La desigualdad del estrés por calor (Eos: Earth And Space Science News, 2023-09-26T12:15:35+00:00)
“Este resultado fue muy interesante – que este nivel de desigualdad y segregación se correlacionara tan fuertemente con los niveles de disparidad de calor,”
dijo.

Proteger a los más vulnerables

“Estudios como este, que buscan comprender más a fondo las disparidades existentes en la exposición al calor, son importantes para identificar qué comunidades
corren mayor riesgo de sufrir cambios ambientales relacionados al cambio climático, como el calor extremo que cada vez empeora más”, dijo Tummala. Se necesitan
medidas de salud pública y estrategias de mitigación para proteger a los ciudadanos con mayor riesgo de sufrir calor – especialmente cuando el aumento de las
temperaturas se vuelve más común.
</item 64>

<item 65>
A scientist reckons with climate grief (Yahoo News, 2023-12-24T13:06:02+00:00)
Roosters crowed. A tear dripped down Ethan’s cheek.

“Let’s dedicate our work today to the Amazon,” Ethan said, outlining for the group how the work planned would sequester carbon and show people they could live
without fossil fuels and that they could take meaningful action against climate change, even as world governments failed them.

(Estimates of when the Amazon could “tip” and transition to savannah vary. Timothy Lenton, a University of Exeter professor who studies climate tipping points
and the Amazon’s resilience, said most estimates suggest the Amazon could cross a threshold as soon as 2 degrees C of warming.)

Life at the Possibility Alliance carried on. Will Foley, who hitchhiked from Florida to stay at the homestead, swung a scythe to clear brush. Frankie Williams
and Max Kurke, recent college graduates living at the alliance as summer apprentices, piled wood while wearing oversize sun hats. Ethan corralled goats for “mob
grazing,” a process he says helps sequester carbon.
</item 65>

<item 66>
‘Zoom fatigue’ is common struggle for remote workers. Here’s how to handle it, according to experts (FOX News - Health, 2023-12-01T11:25:35+00:00)
CAN YOU AVOID END-OF-THE-YEAR CAREER BURNOUT? JOB EXPERTS REVEAL SECRETS

Corcoran agreed, noting that many report feeling livelier, happier and more active during in-person meetings.

"Because video platforms artificially limit our perspective, we miss the cues we’re used to from live, in-person interactions," she told Fox News Digital.

"As social beings, we’re highly attuned to these cues, and it takes more work for us to look for and process them in the virtual environment, leading to the
fatigue we experience."

Even beyond the workplace, Elliott noted that people are using video in more personal contexts than ever before, such as sharing reels on social media and
calling loved ones on FaceTime.

"Because video platforms artificially limit our perspective, we miss the cues we’re used to from live, in-person interactions."

"This can further exacerbate the problem if you're already spending a significant portion of your day on Zoom," he said.
</item 66>

<item 67>
Gen Z just saw the worst war in Israel in 50 years break out all over the internet, but they were raised on 'disturbing images' (Fortune,
2023-10-10T20:17:09+00:00)
But they’re not just reading about the detrimental effects of human-caused global warming, they’re living through the consequences themselves.

This summer reached record-breaking temperatures, with July being the hottest month the planet has seen in over 100,000 years. As a result, Arizona experienced
a monthlong heat wave with temperatures at or above 110 degrees every day. Deadly fires broke out across the Mediterranean; suffocating smoke from Canadian
wildfires blanketed New York City and the Northeast for days; and ice melt in the Arctic accelerated.

And extreme heat is likely here to stay—and get worse—unless countries can rapidly reduce their carbon emissions. That’s why Gen Z is more concerned with
sustainability than any generation before them.
</item 67>

<item 68>
A new hydrogel could help pull drinking water from the air (Science News For Students, 2023-11-03T10:30:00+00:00)
This is another in our series of stories identifying new technologies and actions that can slow climate change, reduce its impacts or help communities cope with
a rapidly changing world.

We all need clean water to survive. Yet across the planet, more than one in every four people live in places without enough. And climate change is making this
worse. Now scientists have created a new salty gel. It sucks record-breaking amounts of moisture out of the air to make fresh drinking water — even in dry
climates.

Carlos Díaz-Marín is a mechanical engineer at the Massachusetts Institute of Technology (MIT) in Cambridge. His team is developing a device to address water
shortages. They want it to affordably pull water from air without a need for electricity. The key ingredient: a new, super-salty gel.

A hydrogel is a mesh of large molecules called polymers. The new hydrogel captures humidity — water vapor — from the air. As it does so, it expands like a
sponge in water.
</item 68>

<item 69>
EU fires urgent warning at Elon Musk’s X over illegal content and disinformation following Hamas attacks (TechCrunch, 2023-10-10T23:47:38+00:00)
This video certainly doesn't show a new air assault on Israel by Hamas militants, because it's actually from the video game Arma 3. pic.twitter.com/IcX7xs8QDp —
Shayan Sardarizadeh (@Shayan86) October 9, 2023

Last night, we saw a totally false claim about Israel bombing a church in Gaza go viral, thanks to multiple blue tick accounts repeating an unverified claim
that had no evidence to back it up. Musk has created a fundamental issue with Twitter's credibility in moments of crisis. https://t.co/T70G2oNDZH — Eliot
Higgins (@EliotHiggins) October 10, 2023

The problem for Musk is the DSA regulates how social media platforms and other services that carry user-generated content must respond to reports of illegal
content like terrorism.

It also puts legal obligation on larger platforms — including X — to mitigate risks from disinformation.
</item 69>

<item 70>
The housing winter arrives early as existing home sales crash to Great Recession levels and the long-feared ‘deep freeze’ sets in (Fortune,
2023-10-20T20:30:29+00:00)
After a long, hot summer that saw mortgage rates creep ever higher, October has brought an early winter for the housing market. Existing-home sales dropped a
stunning 15% in September on a year-over-year basis to a seasonally adjusted annual rate of 3.96 million transactions, according to the National Association of
Realtors (NAR). That’s the lowest figure in 13 years, since 2010, when the world economy, and particularly the U.S. housing market, were struggling to pull out
of the Great Financial Crisis.

Contributing factors to the continuous decline in home transactions include surging mortgage rates (which just hit 8% this week—a record in the 21st century),
low inventory levels, and home prices that refuse to stop rising. In other words, there aren’t enough homes to buy, money isn’t cheap anymore, and the ones for
sale are too rich for most homebuyers’ blood.
</item 70>

<item 71>
Gen Z just saw the worst war in Israel in 50 years break out all over the internet, but they were raised on 'disturbing images' (Fortune,
2023-10-10T20:17:09+00:00)
workforce, but they’re already radically redefining the meaning of work.

Gen Zers want a sense of purpose, so they prioritize environmental, social, and governance (ESG) in the workplace, which encompasses their companies taking
accountability for their sustainability and environmental impacts, providing education and awareness for social issues, and ensuring diverse and inclusive
boards and teams.

And it tracks: Roughly two-thirds of Gen Zers say they frequently speak about important societal issues while at work, according to the Edelman report. They’re
also influencing their older coworkers when it comes to areas like work-life balance, fair pay, and employers’ involvement on social issues.

Gen Z’s financial stress

But don’t forget, Gen Zers have also lived through a global pandemic that shuttered the world for nearly two years, two recessions, and a mounting student debt
crisis, leaving them with little savings but an abundance of financial despair.
</item 71>

<item 72>
Patterns of Surface Warming Matter for Climate Sensitivity (Eos: Earth And Space Science News, 2023-10-31T12:03:09+00:00)
Winton, M., K. Takahashi, and I. M. Held (2010), Importance of ocean heat uptake efficacy to transient climate change, J. Clim., 23, 2,333–2,344,
https://doi.org/10.1175/2009JCLI3139.1.

Wills, R. C. J., et al. (2022), Systematic climate model biases in the large-scale patterns of recent sea-surface temperature and sea-level pressure change,
Geophys. Res. Lett., 49, e2022GL100011, https://doi.org/10.1029/2022GL100011.

Zhou, C., et al. (2021), Greater committed warming after accounting for the pattern effect, Nat. Clim. Change, 11, 132–136,
https://doi.org/10.1038/s41558-020-00955-x.
</item 72>

<item 73>
New ultrathin materials can pull climate-warming CO2 from the air (Science News For Students, 2023-12-15T11:30:00+00:00)
So water and oxygen make MXenes less reactive. But scientists think they can overcome this problem by tweaking MXenes’ structure. Capping the materials’ edges
with bulky salts, for instance, could shield MXenes from damage by oxygen.

It’s also hard, right now, to make large amounts of MXenes. In the lab, researchers can make only several kilograms (pounds) in a single batch. Several
companies are working out how to boost batch sizes.

But Thakur points out one irony: Making MXenes for carbon capture can have a big carbon footprint. It takes a lot of electricity to get the heat needed to make
them, she notes. Much of that electricity is made using CO 2 -spewing fossil fuels. It’s important to make sure that the energy used to make these materials
doesn’t spew more CO 2 than the MXenes can later sop up. Otherwise, that would defeat their use in carbon capture.
</item 73>

<item 74>
Gen Z just saw the worst war in Israel in 50 years break out all over the internet, but they were raised on 'disturbing images' (Fortune,
2023-10-10T20:17:09+00:00)
Roughly 60% of Gen Zers say they are stressed about money this year more than last year, according to a Bankrate survey from July. It’s no surprise either—85%
of Gen Zers say that they couldn’t afford one month’s expenses if they lost their job today.

And since young people are typically affected by inflation the most, as they are the most likely to work part-time or low-paying jobs, this economic climate may
have left Gen Z with permanent “psychological scars,” one expert says.

“How can young people build careers or wealth if they don’t have jobs, and prices of goods and services continue to increase?” Dayo Abinusawa, founder of
London’s Awa Business School and a former lecturer at Cambridge University’s Judge Business School, previously told Fortune.

One Fidelity survey backs this argument: 45% of 18- to 35-year-olds “don’t see a point in saving until things return to normal.”
</item 74>

<item 75>
A scientist reckons with climate grief (Yahoo News, 2023-12-24T13:06:02+00:00)
The searing temperatures killed a dogwood tree in his front yard. His productivity slowed — he couldn’t focus on science.

Kalmus had dreamed of making a life in the Pacific Northwest, which he felt might be buffered from the worst of climate change. That same year, a heat wave —
considered nearly impossible if not for the influence of climate change — seared the region for three days, killing hundreds of people, buckling roadways and
sending overheated baby birds jumping from their nests and to their deaths.

“That’s when I realized that no place was safe,” Kalmus said. His family relocated to North Carolina, for his wife Sharon’s work, but the experience planted a
seed:

If he couldn’t stop climate change and he couldn’t avoid it, could he at least find a better way to survive it?

Life at the homestead

Kalmus knew what would not work.

“I very quickly eliminated the idea of being a prepper — you know, hoarding beans and ammunition,” he said.
</item 75>

<item 76>
New ultrathin materials can pull climate-warming CO2 from the air (Science News For Students, 2023-12-15T11:30:00+00:00)
Otherwise, that would defeat their use in carbon capture.

Educators and Parents, Sign Up for The Cheat Sheet Weekly updates to help you use Science News Explores in the learning environment Client key* E-mail Address*
Go Thank you for signing up! There was a problem signing you up.

MXenes also cost a lot to make. The high cost of making these materials would be less important if they could withstand thousands of CO 2 capture-and-release
cycles. That way, scientists wouldn’t have to keep making new MXenes.

So far, no one has tested MXenes’ durability for stored CO 2 removal and reuse. Still, it helps that MXenes are mechanically rugged. Research has shown that
certain types can be as strong as steel.

The Riverside group’s new paper also points to a related family of nanosheets that may prove good CO 2 sponges. Made from MXenes, they’re known as MBenes,
because the “X” layer is made up of boron atoms.
</item 76>

<item 77>
Bringing aqueous rechargeable zinc iodine batteries to the mainstream energy market (Advanced Science News, 2023-09-26T11:50:40+00:00)
New research aims to improve the stability and safety of alternatives to rechargeable lithium-ion batteries using aqueous zinc and hydrogels.

The demand for rechargeable batteries as a result of the growth of both the personal electronics and electric vehicle markets has grown steadily over the last
decade. Lithium-ion batteries are one of the technologies that have emerged and matured due to this demand.

In 2020, Statista estimated that lithium-ion batteries accounted for 185 gigawatts (GWh) of energy consumed, and this energy demand is projected to reach 2,035
GWh by 2030. Most of this growth is accounted for by the increased desire for electric vehicles as people turn away from fossil fuels.

While it is undeniable that lithium-ion batteries are more environmentally friendly than fossil fuels and while they are also relatively inexpensive, these
batteries aren’t perfect.
</item 77>

<item 78>
Patterns of Surface Warming Matter for Climate Sensitivity (Eos: Earth And Space Science News, 2023-10-31T12:03:09+00:00)
Feedbacks calculated from observations or from atmosphere-only model simulations forced with the observed surface warming pattern over the past couple of
decades imply less warming than those from model simulations with a fully interactive ocean, which have the freedom to create their own surface warming patterns
[e.g., Gregory et al., 2020].

The third strand of research came from oceanography, showing that the atmospheric cooling effect of ocean heat uptake differs depending on where it occurs: One
unit of ocean heat uptake in high latitudes cools Earth more effectively than the same unit taken up by the low-latitude oceans. This difference is relevant
because the largest heat uptake by the ocean occurs at higher latitudes. The effect, termed ocean heat uptake efficacy, turns out to be another manifestation of
the dependence of radiative feedbacks on surface temperature patterns [Winton et al., 2010; Lin et al., 2021].
</item 78>

<item 79>
Patterns of Surface Warming Matter for Climate Sensitivity (Eos: Earth And Space Science News, 2023-10-31T12:03:09+00:00)
The reason for the poor predictive power of the climate record from past decades is that the observed surface warming pattern caused feedbacks that were more
stabilizing than the ones projected for the future. The warming was particularly pronounced in the sweet spots of the western Pacific and the subtropical
eastern Pacific—a perfect combination for enhanced radiative damping (Figure 2, left). In particular, low-lying cumulus clouds in the eastern Pacific covered a
larger area and reflected more sunlight back to space than studies suggest they will in the future.

Difficulty in quantifying the pattern effect stems from uncertainties in observed surface temperature trends, the magnitude of ocean heat uptake, and the short
observational record of Earth’s energy budget.

Importantly, the measurement and magnitude of the observed pattern effect are still debated and uncertain.
</item 79>

<item 80>
La desigualdad del estrés por calor (Eos: Earth And Space Science News, 2023-09-26T12:15:35+00:00)
En vecindarios sin parques ni árboles grandes, donde el asfalto y los edificios absorben e irradian el calor del verano, a los residentes les puede resultar
difícil escapar de las temperaturas extremas tanto en interiores como en el exterior. Este tipo de exposición continua puede ser muy peligrosa. El cuerpo se
vuelve incapaz de enfriarse adecuadamente mediante la sudoración. La exposición crónica al calor excesivo tiene un impacto en la salud cardiovascular,
respiratoria y mental, dijo Tummala. “La exposición prolongada a temperaturas nocturnas elevadas puede afectar la calidad del sueño y la salud mental y
cardiaca,” dijo. “Estás constantemente a una temperatura elevada con la que tu cuerpo tiene que lidiar”.
</item 80>

<item 81>
A scientist reckons with climate grief (Yahoo News, 2023-12-24T13:06:02+00:00)
He is fixated on them.

Kalmus, 49, thinks civilization is on the path to break down, the Biden administration is clueless on climate, and that he might get fired from his job at NASA
if he is arrested for a third time protesting what he views as downright madness: the continued use of fossil fuels.

Kalmus visited the seaside town of Belfast, Maine, in July and August to visit the Possibility Alliance homestead as he looked for inspiration on how to best
live with the effects climate change. (Evan Bush / NBC News)

“It’s kind of weird and lonely,” he said. “People don’t want to talk about this stuff at parties.”

Kalmus, whose strident tweets reach some 340,000 followers on X, is at the vanguard of a group of scientists who are increasingly disillusioned and growing
convinced that more radical action is needed to wake up political leaders.
</item 81>

<item 82>
Fortnite is the latest game to entice players with a portal to the past (TechCrunch, 2023-10-30T19:18:39+00:00)
Nostalgia sells in 2023

Epic’s decision to turn back the clock might seem small to anyone who hasn’t dropped in off the Battle Bus, but it’s an interesting reflection of the state of
gaming right now. Games — and gamers’ tastes — are increasingly following the wider entertainment trend of digging up familiar stories and repackaging them.

Game developers seemed to believe for a time that cutting-edge graphics and hyper-realism were what consumers really wanted, but gamers’ appetites have trended
toward retro visuals, nostalgia and familiar game worlds more and more. That lower bar for visual fidelity also opens the doors for inventive indie games that
don’t rely on big budgets to shine, but the world’s biggest game developers are riding the wave too.

This year’s hit new Zelda game Tears of the Kingdom literally built a new game on top of the old one and remains a strong contender for Game of the Year.
Competition is stiff though, more so now that Nintendo just casually dropped Super Mario Bros.
</item 82>

<item 83>
A scientist reckons with climate grief (Yahoo News, 2023-12-24T13:06:02+00:00)
Neighbors drop by without notice.

“We’ve created what existed 100 years ago,” Ethan Hughes said.

On a steamy August morning, Kalmus found himself huddled around a faded picnic table at the center of the homestead in Belfast, Maine, sipping his coffee with a
rare breed — people as alarmed by climate change as him.

climate scientist environmental (Evan Bush / NBC News)

Ethan, the charismatic, folksy co-founder of the Possibility Alliance, started the day off with a poem about a deer in the forest and then began to outline
daily chores — chopping wood, building a new deck, caring for goats.

Soon, talk turned to climate change and Kalmus’ grief began to flow as he shared findings from unpublished research on his projections of heat in moderate
emissions scenarios through the year 2300.

“Even in the coolest time of day, people will be dying if they don’t have air conditioning,” Kalmus told the group.

“Everything is already spinning out of control,” said Sarah Wilcox-Hughes, dismayed.
</item 83>

<item 84>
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
</item 84>

<item 85>
'We know far more about the deep ocean than the moon or Mars,' says explorer Jon Copley (Live Science: The Most Interesting Articles, 2023-09-28T11:01:16+00:00)
We can go out at night and if we look at the sky, we might wonder about what's going on up there. But you can't glance into the deep sea in the same way, so it
has become a realm of myth and darkness. Even the names of the deepest bits of the deep sea — the abyssal plains and the hadal zone — evoke that kind of
underworld. It's nice to be able to shine a light on that for people and to highlight how our lives are connected to it.

The deep sea and the names we give some its features evoke "some kind of underworld," says Jon Copley. (Image credit: A. Martin UW Photography via Getty Images)

SP: Speaking of the sky, how does exploring the deep ocean inform the search for life outside our solar system ?

JC: Deep sea exploration has shown us that the range of conditions under which life can thrive is far greater than we imagined.
</item 85>

<item 86>
Gen Z just saw the worst war in Israel in 50 years break out all over the internet, but they were raised on 'disturbing images' (Fortune,
2023-10-10T20:17:09+00:00)
Some Gen Zers have even adopted the mentality that “money isn’t real” and are justifying spending on items to “treat themselves” amid a bleak reality.

Why it matters

Of course, every generation has lived through era-defining historical events. Millennials remember the 9/11 terrorist attacks and the U.S. invasion of Iraq.
Baby boomers lived through the civil rights movement and the Vietnam War. But no other generation has been plugged into the world through the internet from such
a young age like Gen Z.

Gen Z is already wielding their power in notable and sometimes comical ways. In June 2020, teenage TikTok users (with the help of K-pop fans) claimed to have
sunk a Trump campaign rally by registering for thousands of tickets with no intention of actually attending.
</item 86>

<item 87>
Hitting the Books: We are the frogs in the boiling pot, it's time we started governing like it. (Engadget, 2023-10-01T14:30:34+00:00)
The thing we’re jacked into and collectively creating seems more like a global endocrine system than anything we might have visualized in the years while
“cyber” was a prefix. This may seem a banal observation, given that Marshall McLuhan was talking about the global nervous system more than fifty years ago. We
had enthusiasm about cybernetics and global connectivity over the decades and, more recently, a revitalization of theory about networks and kinship and rhizomes
and all the rest. (The irony is that with fifty years of talk on “systems thinking,” we still have responses to things like COVID-19 or climate that are almost
antithetical to considering interconnected systems — dominated by one set of expertise and failing to incorporate the social sciences and humanities). So —
globally connected, yet divided into silos, camps, echo-chambers, and so on. Social media platforms are acting as agents, structuring our interactions and our
spaces for dialogue and solution-building.
</item 87>

<item 88>
New ultrathin materials can pull climate-warming CO2 from the air (Science News For Students, 2023-12-15T11:30:00+00:00)
For comparison, a sheet of paper is 100,000 times thicker.

MXenes normally come as stacks of these individual sheets. The many separate sheets inside a stack add up to a huge overall surface area. It’s like how the
combined surface area of all the pages in a book is much larger than that of just the covers.

In fact, the total surface area contained in one gram (1/400 ounce) of MXene “can cover a football field,” notes Per Persson. He’s a materials scientist at
Linköping University in Sweden.

Atoms across MXenes’ large surface areas can interact with their environment. That includes grabbing carbon dioxide, or CO 2, out of the air around them — a
process called carbon capture.

The white exhaust leaving smokestacks at this coal-fired power plant in Arizona is largely steam. Not visible is the carbon dioxide gas also leaving those
stacks.
</item 88>

<item 89>
Israel's blockade of Gaza means that a region the size of Philadelphia faces a real risk of starvation, says Peace Studies scholar (Fortune,
2023-10-13T19:50:48+00:00)
This article is republished from The Conversation under a Creative Commons license. Read the original article.
</item 89>

<item 90>
The housing winter arrives early as existing home sales crash to Great Recession levels and the long-feared ‘deep freeze’ sets in (Fortune,
2023-10-20T20:30:29+00:00)
housing market set off the dominoes that became the Great Financial Crisis that defined a whole decade economically—and in some ways, our current predicament.

In 2010, the last time existing home sales were so low, the global economy was on life support and the Fed slashed interest rates down to zero to revive the
flatlining patient—fueling an “everything bubble” that inflated all kinds of assets along the way, not the least, housing. The zero-rate regime persisted until
the highest inflation in 40 years surprised many economists and prompted the massive series of rate hikes that have brought us to the once-unthinkable 8%
mortgage.

Some onlookers saw what was coming, for instance Zillow, which warned in May that housing would enter a “deep freeze” if the debt limit standoff failed to
resolve and America defaulted, as that would send mortgage rates up to 8%. Of course, the default was averted, but here we have arrived at 8% mortgage rates
anyway.
</item 90>

<item 91>
Patterns of Surface Warming Matter for Climate Sensitivity (Eos: Earth And Space Science News, 2023-10-31T12:03:09+00:00)
To restore the energy balance, the planet must warm. But warming causes changes in the climate system: The concentration of water vapor—a greenhouse gas—in the
atmosphere increases, the spatial coverage of highly reflective snow and sea ice decreases, and cloud properties change. These and other radiative feedbacks
amplify or dampen how much the planet warms in response to the forcing. Hence, for a given forcing, the feedbacks determine the climate sensitivity.

A degree of global warming spread out evenly will cause a different radiative response than if that same warming is concentrated in a climate sweet spot.

For decades, researchers assumed that global mean radiative feedbacks mostly depend on global mean temperature [Gregory et al., 2004].
</item 91>

<item 92>
Hitting the Books: We are the frogs in the boiling pot, it's time we started governing like it. (Engadget, 2023-10-01T14:30:34+00:00)
Scholars have argued that putting too much emphasis on the platforms can be too simplistic and reeks of technological determinism; they have also pointed out
that cultures like the United States’ and the legacy media have a long history with post-truth. That said, there are certainly dynamics going on that we did not
anticipate, and we don’t seem quite sure what to do with them, even with multiple areas of scholarship in communication, disinformation, and social media and
democracy working on these inquiries for years.

What seems clear is that the Internet is not the connectedness we imagined. The ecology and spirituality of the 1960s, which shaped and structured much of what
we see as energy democracy and the good future today, told us we were all connected. Globally networked — it sounds familiar, like a fevered dream from the
1980s or 1990s, a dream that in turn had its roots in the 1960s and before.
</item 92>

<item 93>
Republicans still don’t know how to talk to young voters online (TechCrunch, 2023-10-02T21:42:14+00:00)
Critics on both the right and the left described the launch as a disaster.

Conservative organizations have proven especially out of their depth when facing the wrath of extremely online social media users, who mobilize trolling for
social justice. In 2020, TikTok users reserved hundreds of tickets for a Trump rally and never showed up, leaving the president to face swaths of empty seats.
When a Texas anti-abortion group opened an anonymous tip form to enforce the state’s ban on abortion after six weeks, Gen Z activists flooded the site with
Shrek porn. This year, TikTok and Twitter users shut down the Missouri attorney general’s tip form for reporting clinics that provide gender-affirming care.
Within days of launching, the site was spammed with fanfiction, satirical anecdotes about kids getting “transed” and fanfiction. The attorney general’s press
secretary blamed the site’s downfall on activists “hacking the system.”
</item 93>

<item 94>
‘Zoom fatigue’ is common struggle for remote workers. Here’s how to handle it, according to experts (FOX News - Health, 2023-12-01T11:25:35+00:00)
"And this meant a lot of time looking at each other on-screen instead of in person."

Long after the pandemic, many of these habits have persisted.

"This video-ing of each other, it turns out, is far more tiring to humans than actually being together," said Nassar.

"One reason is that our brains are wired for actual in-person interactions, not wired for interactions on the screen."

Impacts of Zoom fatigue

While video calls can be convenient, Elliott warned that staring at a computer or phone screen for extended periods of time can result in negative mental health
consequences .

"Zoom fatigue can aggravate stress, anxiety and burnout among workers," he told Fox News Digital.

"Our brains are wired for actual in-person interactions, not wired for interactions on the screen."

"Some people share that spending so much time interacting on screens makes it difficult to interact in real life."

CAN YOU AVOID END-OF-THE-YEAR CAREER BURNOUT?
</item 94>

<item 95>
The housing winter arrives early as existing home sales crash to Great Recession levels and the long-feared ‘deep freeze’ sets in (Fortune,
2023-10-20T20:30:29+00:00)
And he’s not hopeful we’ll see home prices drop anytime soon: “Absent any negative shocks to the broader economy that would either boost excess supply of homes
on the market or fuel an uptick in unemployment, we continue to expect home prices to rise at a slow pace.” In fact, he predicts we’ll see home prices rise by
1.8% by the end of the year, with a 3.5% increase by the end of 2024.

Looking at more recent housing inventory data makes the issue even more stark. Between September 2018 and September 2023, the average number of homes on the
market dropped a whopping 60% to fewer than 700,000 active listings, according to Realtor.com.

“Unlike the turn of the millennium, house prices today are rising alongside mortgage rates, primarily due to low inventory,” Sam Khater, Freddie Mac’s chief
economist, said in a statement released Sept. 29.
</item 95>

<item 96>
‘Zoom fatigue’ is common struggle for remote workers. Here’s how to handle it, according to experts (FOX News - Health, 2023-12-01T11:25:35+00:00)
"All these video-based calls can quickly lead to video fatigue if you're not mindful and take care to protect your mental health and well-being ."

Strategies that can help

Just because a meeting is scheduled on Zoom or a similar video conferencing platform doesn't mean you need to be on video for the call, Elliott pointed out.

"When it makes sense, particularly if it's a large meeting where your input will be less frequent or nonexistent, you might opt to turn your video off from time
to reduce Zoom fatigue," he advised.

The expert also recommended taking adequate breaks away from the computer, even if it's for just a few minutes, throughout the day.

"It can be tempting, but try to avoid looking at another screen, such as your phone, during this break, since you want to avoid swapping one digital toxin for
another," Elliott said.

For those leading a video meeting, Corcoran suggested starting with a quick off-camera stretch break or mindfulness exercise to increase attention and focus.
</item 96>

<item 97>
Dropout’s dropping CollegeHumor on its 5th anniversary — here’s why and what the future holds (Polygon, 2023-09-26T17:35:00+00:00)
But we’ve given them names and voices. And now we’ll see! Now we’ll see how glib they are!

Reich: David Attenborough couldn’t do this!

Sam, that reminds me of something you said to NPR earlier this year, about how you found success with Dropout in, instead of going broad for the viral video,
going for “something that feels special to a small group of people.” Has five years of Dropout inspired any advice for creators, or producers, or fans —
basically anyone who’s looking to get away from algorithmically powered viral demand, to other platform structures?

Reich: My advice is find a better business model. I think we live in an era of online content right now that is being defined and shaped by algorithms. And
that’s true no matter the platform. I think different platforms are shaping content in different ways, and that’s kind of exciting as a creator. Like, Which of
these sports am I most excited to play?
</item 97>

<item 98>
Patterns of Surface Warming Matter for Climate Sensitivity (Eos: Earth And Space Science News, 2023-10-31T12:03:09+00:00)
In addition to our growing knowledge of the pattern effect, we also have learned that radiative feedbacks depend on global mean temperature itself: Warming
Earth by 1 K from the LGM emphasizes different feedbacks (e.g., the sea ice albedo feedback) than warming by 1 K from a Miocene hothouse world or warming from 4
to 5 K in a high-emission scenario in a century or two from today (e.g., the water vapor feedback [Bloch-Johnson et al., 2021]). The pattern effect and the
feedback temperature dependence add uncertainties to estimates of climate sensitivity based on the paleorecord, but quantifying their effects would make these
records more relevant to constraining climate sensitivity and expected future warming.

Outstanding questions concern how representative pattern changes in the past century, the past millennium, or quasi-equilibrated times millions of years ago are
of expected future changes.
</item 98>

<item 99>
10 scorching-hot discoveries made about the sun in 2023 (Live Science: The Most Interesting Articles, 2023-12-24T14:00:00+00:00)
However, much more work is needed before any concrete conclusions can be made.

'Ghost particles' could reveal hidden dark matter

Neutrinos spat out by the sun could lead us to a hidden treasure trove of dark matter. (Image credit: Artistic rendering by Christopher Dessert, Nicholas L.
Rodd, Benjamin R. Safdi, Zosia Rostomian (Berkeley Lab), based on data from the Fermi Large Area Telescope.)

The sun may be harboring hidden particles of dark matter in its fiery guts and neutrinos , or "ghost particles" that are spat out by the sun, could be the key
to finding them , a pre-print paper published in August suggested.

Dark matter is an elusive type of matter whose identity is still a mystery to scientists. Dark matter rarely interacts with regular matter or light but when it
does it is theorized to emit neutrinos, which have almost no mass and no electrical charge.
</item 99>

<item 100>
A scientist reckons with climate grief (Yahoo News, 2023-12-24T13:06:02+00:00)
During his time in Belfast, Kalmus strummed a mandolin in a Celtic folk music group that meets at the eco-village, along with his son Zane, Wilcox-Hughes and
her daughter, Etta. He picked berries and ate fresh goat cheese and helped Ethan load hay into a neighbor’s barn.

climate scientist music group (Evan Bush / NBC News)

He spoke at the local library about climate change. He shared art, food and labor with neighbors. He saw how a community was sprouting up around the Possibility
Alliance — people willing to sacrifice the conveniences of a modern life built on fossil fuels.

He felt safer here and more energized to work.

It wasn’t about the place, but the people, he realized.

People at the center

Maine, like anywhere else, isn’t immune to climate change. But here, at least, he had people who understood his angst, who could share music and joy, who were
willing to make their own sacrifices, and who were trying to prepare their community in the way they thought was best.
</item 100>

<item 101>
The fate of US venture capital in China teeters on uncertainty (TechCrunch, 2023-11-25T09:32:47+00:00)
Driven by a confluence of factors, from China’s crackdown on the tech industry to escalating U.S.-China tensions, some of these investors are now turning their
gaze to opportunities abroad, tracing the footsteps of a new generation of Chinese-founded startups that are expanding overseas.

Between a rock and a hard place

Since their entry into China in the late 1990s, American venture capital firms, led by powerhouses like Sequoia Capital, IDG Capital and GGV, have played a
major role in funding high-risk, high-reward startups in the country’s consumer internet sector. This two-decade-long mutually beneficial relationship, however,
now hangs in the balance as changes at home and abroad diminish the pool of investment opportunities for outside financiers.

In recent years, Beijing’s sweeping tech crackdowns have introduced a new sense of uncertainty to investors.
</item 101>

<item 102>
'We know far more about the deep ocean than the moon or Mars,' says explorer Jon Copley (Live Science: The Most Interesting Articles, 2023-09-28T11:01:16+00:00)
The idea that chemosynthesis — where life is powered by a form of chemical energy instead of sunlight with photosynthesis — could sustain whole populations of
animal species was impossible, until we discovered hydrothermal vents and other, similar habitats.

Deep sea vents also glow very faintly — too faintly for the human eye to see, but bright enough that microbes can use it as an energy source. Again, it expands
our notion of what's possible in the cosmos, because you don't necessarily have to be that close to a bright star, potentially, to sustain life.

"Deep Sea: 10 Things You Should Know" is available in the U.K. to order on Amazon .

This interview has been condensed and lightly edited for length.

Deep sea creatures have evolved extreme strategies to cope with their environment. Read about the trials and tribulations of their sex lives in this excerpt
from "Deep Sea: 10 Things You Should Know."
</item 102>

<item 103>
Patterns of Surface Warming Matter for Climate Sensitivity (Eos: Earth And Space Science News, 2023-10-31T12:03:09+00:00)
Author Information

Maria Rugenstein (maria.rugenstein@colostate.edu), Colorado State University, Fort Collins; Mark Zelinka, Lawrence Livermore National Laboratory, Livermore,
Calif.; Kristopher B. Karnauskas, University of Colorado Boulder; Paulo Ceppi, Imperial College London, London; and Timothy Andrews, Met Office Hadley Centre,
Exeter, U.K.

Citation: Rugenstein, M., M. Zelinka, K. B. Karnauskas, P. Ceppi, and T. Andrews (2023), Patterns of surface warming matter for climate sensitivity, Eos, 104,
https://doi.org/10.1029/2023EO230411. Published on 31 October 2023.

Text © 2023. The authors. CC BY-NC-ND 3.0

Except where otherwise noted, images are subject to copyright. Any reuse without express permission from the copyright owner is prohibited.
</item 103>

<item 104>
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
</item 104>

<item 105>
The housing winter arrives early as existing home sales crash to Great Recession levels and the long-feared ‘deep freeze’ sets in (Fortune,
2023-10-20T20:30:29+00:00)
And while we haven’t seen home sales activity levels this low since the 2000s, the housing market more closely mimics that of the ’80s, according to a report
published this week by Fortune 500 financial services company First American.

“Today’s housing market isn’t anything like the housing market of the mid-2000s,” First American’s Fleming wrote in a Tuesday report titled “1980s Déjà Vu for
the Housing Market.” “The housing market today is not overbuilt, nor is it driven by loose lending standards, subprime mortgages, or homeowners who are highly
leveraged.”

While some economic factors are stronger today than they were during the GFC, housing affordability is undeniably worse.

“While housing and more generally consumer fundamentals are in a much stronger position today, affordability for the incremental buyer is worse than it was at
the peak in 2006 before the crash,” Roger Ashworth, a managing director at Goldman Sachs, wrote in a credit strategy research paper released last week.
</item 105>

<item 106>
A scientist reckons with climate grief (Yahoo News, 2023-12-24T13:06:02+00:00)
But he found himself daydreaming of a simpler life, where he could keep bees, grow vegetables and press cider to drink on a Friday night and live closer to the
land.

Visiting the Possibility Alliance, a sprawling 11-acre homestead filled with fruit trees, goats, chickens and a garden, allowed him to scratch an itch he’d
entertained for much of his adult life.

The Hughes family, which operates the homestead, and its guests live largely without electricity or modern technology.

The family of four doesn’t fly because of climate concerns and also doesn't own a car. Their main use of fossil fuels is to take passenger trains to climate
protests.

They try to eschew capitalism and have built, instead, a "gift economy" where resources are shared and skills are traded among neighbors in this tiny corner of
Maine. They grow much of their own food, hold trainings for climate protesters and plan to host refugees as climate disasters worsen.

Nights are illuminated by candlelight. Neighbors drop by without notice.

“We’ve created what existed 100 years ago,” Ethan Hughes said.
</item 106>

<item 107>
The shipping industry’s boom-and-bust cycle is so severe carriers face going from bumper profits to losing money in the space of a few years: 'I'm certainly
concerned' (Fortune, 2023-11-12T17:51:37+00:00)
Companies including clothing brand Under Armour Inc. and furniture maker Lovesac Co. cited relief from lower ocean shipping expenses over the past quarter.

With inflation eating away at their paychecks, consumers are being cautious about spending and seeking cheaper ways to have parcels delivered.

“Our own data tells us that the wider economic picture may be having an influence on the services our customers opt for, with many looking for more
cost-effective shipping options,” said Karen Reddington, president of FedEx Express Europe. “We expect external business conditions to be challenging in the
near term, and there remains uncertainty with respect to the timing of demand recovery.”

Read More: Powell Says Fed to Be Careful, Won’t Hesitate to Hike If Needed

For the container carriers, the cost of moving merchandise can’t stay this low indefinitely, because their expenses are heading in the opposite direction.
</item 107>

<item 108>
The housing winter arrives early as existing home sales crash to Great Recession levels and the long-feared ‘deep freeze’ sets in (Fortune,
2023-10-20T20:30:29+00:00)
Indeed, existing-home sales prices topped $306,000, a 5% increase since the year began, according to the Case-Shiller U.S. National Home Price Index.

“As has been the case throughout this year, limited inventory and low housing affordability continue to hamper home sales,” NAR chief economist Lawrence Yun
said in a statement. “The Federal Reserve simply cannot keep raising interest rates in light of softening inflation and weakening job gains.” The Fed has raised
rates several times this year, with Chair Jerome Powell arming his “higher for longer” stance.

Declining housing inventory levels also contribute to the drop in housing transactions. Housing inventory is down 8.1% from this time last year, according to
NAR. Some real-estate experts and economists argue that housing affordability is even worse now than during 2008, when a damaging downturn in the U.S.
</item 108>

<item 109>
Dissecting impact of Israel-Hamas conflict on markets  (Business Line, 2023-10-14T15:20:36+00:00)
For security reasons, Israel has already told Chevron to shut down its offshore energy platform.

The Middle East crisis brings back memories of the Arab oil embargo of 1973, when OPEC cut oil to supporters of Israel. It used to account for 50 per cent of
the oil production back then. Although non-OPEC production has picked up and OPEC contribution is lower at 32 per cent, it is still sizeable to take oil prices
higher. A 10 per cent rise in crude price will result in global inflation being 0.4 percentage points higher next year.

The war may also impact Suez Canal trade, which is a key maritime route between Asia and Europe and accounts for 12 per cent of global trade by value and much
larger by volume; also 5 per cent of world oil trade.

As things stand today, trade may not yet be impacted through the Strait of Hormuz, which lies between Oman and Iran.
</item 109>

<item 110>
Hitting the Books: We are the frogs in the boiling pot, it's time we started governing like it. (Engadget, 2023-10-01T14:30:34+00:00)
Right now, the current plot is about the centralization of discourse on a few corporate platforms. The rise of the platforms brings potential to network
democratic uprisings, as well as buoy authoritarian leaders through post-truth memes and algorithms optimized to dish out anger and hatred. This is a more
challenging story to narrate, because the setting is everywhere. The story unfolds in our bedrooms while we should be sleeping or waking up, filling the most
quotidian moments of waiting in line in the grocery store or while in transit. The characters are us, even more intimately than with climate change. It makes it
hard to see the shape and meaning of this story. And while we are increasingly aware of the influence that shifting our media and social lives onto big tech
platforms has on our democracy, less attention is devoted to the influence this has on our ability to respond to climate change.

Think about these three forces meeting — climate change, authoritarianism, the Internet. What comes to mind?
</item 110>

<item 111>
WTF is going on at OpenAI? We have theories (TechCrunch, 2023-11-18T00:09:53+00:00)
2. Do they disagree on long-term strategy?

Despite being the hottest tech company in the world right now and everyone talking about ChatGPT, OpenAI isn’t exactly a sound business. It’s shoveling money
into the furnace as fast as it can by serving, by all accounts, a fantastically expensive product at bargain-bin prices.

That’s all well and good for a year or two, but at some point that strategy changes from a growth hack to an existential liability. Could Altman and the board
have had irreconcilable differences on where that point lies?

This doesn’t seem so likely. The company has been very deliberately pursuing this very publicly, confidently and on a long-term basis. Altman and the board seem
to be in sync on this, at least for the present.

3. Do the numbers not add up?

On the other hand, could OpenAI be losing even more money than Altman admitted or projected? It seems impossible, but the costs of running this operation have
no precedent, nor really does the operation itself.
</item 111>

<item 112>
New ultrathin materials can pull climate-warming CO2 from the air (Science News For Students, 2023-12-15T11:30:00+00:00)
Not visible is the carbon dioxide gas also leaving those stacks. MXene nanomaterials could be installed at or near the top of each stack to collect much of that
climate-warming CO 2 before it escapes into the open air. Miguel Sotomayor/Moment/Getty Images Plus

MXenes are excellent at snagging CO 2 , Persson says. Some researchers think it’s because CO 2 molecules are just the right size to fit between a MXene’s tight
layers. Persson suspects it’s because CO 2 and MXenes like to share electrons, allowing CO 2 to chemically stick to a MXene’s surface.

What’s more, MXenes chemically ignore other common gases — such as nitrogen, the most abundant gas in Earth’s atmosphere. This could allow MXenes to suck
climate-warming CO 2 out of the air while leaving the rest of the atmosphere alone.

Several research groups have been exploring MXenes’ potential to capture CO 2 from the air.
</item 112>

<item 113>
The obsessive tormenter who made professors’ lives miserable (The Verge, 2023-10-25T13:00:00+00:00)
Over the last two decades, US colleges and universities have emphasized policies to protect students. But some within academia are now calling on institutions
to do more to defend professors and other staff, who are also commonly targeted. Today’s academics have become public figures online and in the media in a
climate of rising political polarization, racism and misogyny, and attacks on intellectualism. In the digital age, many threats to faculty and staff do not just
come from those affiliated with campuses. They can come from individuals anywhere around the world, making harassers harder to track down or punish. Scholars
now appear regularly in the press, maintain their own personal webpages, post regularly on social media, and are encouraged to write for broader audiences —
these are now the expectations of a job once largely confined to their campus and field.
</item 113>

<item 114>
Walks, tech and protein: how to parent your own parents (The Guardian, 2023-10-10T09:00:35+00:00)
In the last few years I’ve witnessed friends and family dashing to help parents with poorly designed online banking systems, unruly fridge alarms, “upgraded”
software that has changed beyond recognition, apps and phones that don’t function as expected, and numerous other technical challenges.

Frankly, technology is often baffling to me, too. Luckily I have kids who delight in parenting me – advising, explaining and guiding me on all things digital.
But studies suggest that this helpfulness might not be as beneficial as we think. Grappling with new and baffling things forces the ageing brain to work in
novel ways. A recent study from the University of Texas involving more than 200 elderly adults found that those who engaged with technology had better cognition
and memory than their non-engaging peers.

Digital engagement – whatever the device – protects the brain

Even the stress we experience while battling with our computer can be helpful, sharpening our mental acuity. The study authors concluded that digital engagement
– whatever the device – protects the brain.
</item 114>

<item 115>
Republicans still don’t know how to talk to young voters online (TechCrunch, 2023-10-02T21:42:14+00:00)
Influencer marketing agencies on both ends of the political spectrum are ramping up their recruitment faster than the Federal Elections Commission can regulate
the industry. This year, the conservative agency Influenceable has been recruiting Gen Z creators to rally behind far-right politicians and parrot GOP talking
points, without disclosing their pay. The tactic irked some Republicans, the Texas Tribune reported, including a Texas state representative who called for an
investigation into the company.

Given the resistance to Republican politicians in online spaces that attract young people, it’s unsurprising that candidates may rely on shadowy agencies like
Influenceable to do the work for them. Republican politicians have a reputation for botching even the most straightforward digital campaigns. In May, Florida
Gov. Ron DeSantis launched his presidential campaign on Twitter Spaces in an audio conversation with Elon Musk. The conversation started late and was so riddled
with technical issues that it ended after just 21 minutes. Critics on both the right and the left described the launch as a disaster.
</item 115>

<item 116>
Patterns of Surface Warming Matter for Climate Sensitivity (Eos: Earth And Space Science News, 2023-10-31T12:03:09+00:00)
The most pressing question is whether climate model simulations will be as far off from observations in the future as they have been relative to recent past
conditions (compare Figure 2, left and right). If this turns out to be the case, how will model biases in surface warming trends be reflected in radiative
feedbacks and global mean warming rates? We need to quantify whether coupled models compensate for their bias in the surface warming pattern and radiative
feedbacks through erroneous ocean heat uptake rates or aerosol forcings.

The advent of global coupled storm- and cloud-resolving models, which currently can simulate only a few months to years at a time, presents an exciting
opportunity. How do we evaluate surface warming patterns and radiative feedbacks in these simulations and compare them meaningfully to observations and coarser
resolution models, knowing that even several decades are not enough to robustly detect a forced trend in some regions?
</item 116>

<item 117>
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
</item 117>

<item 118>
Gen Z just saw the worst war in Israel in 50 years break out all over the internet, but they were raised on 'disturbing images' (Fortune,
2023-10-10T20:17:09+00:00)
That’s why Gen Z is more concerned with sustainability than any generation before them. Just look at Greta Thunberg: The 20-year-old has become one of the
best-known environmental activists, famously speaking at the United Nations in 2019 with scathing words for world leaders:

“You have stolen my dreams and my childhood with your empty words. And yet I’m one of the lucky ones,” Thunberg said. “People are suffering. People are dying.
Entire ecosystems are collapsing. We are in the beginning of a mass extinction, and all you can talk about is money and fairy tales of eternal economic growth.
How dare you!”

Gen Z in the workplace

By 2030, Gen Z will account for nearly one-third of the U.S. workforce, but they’re already radically redefining the meaning of work.
</item 118>

<item 119>
Strategizing for sustainable development (Business World, 2023-11-05T11:26:10+00:00)
The government calls for embedding resilience, sustainability, and nature-based solutions in infrastructure planning and investment to enhance climate
resilience. Likewise, investments in renewable energy are expected not only to enhance energy security but also reduce greenhouse gas (GHG) emissions.

From an economic vantage point, GHG emissions are economic “bads” and are a cause of inefficiency as they get over-produced. Their effects, however, go beyond
national borders, and while the Philippines contributes minimally to global GHG emissions, the World Risk Index 2022 report identifies the Philippines as the
most disaster-prone country in the world.

The government envisions that by 2028: (1) Climate and disaster risk resilience of communities and institutions will increase (2) Ecosystem resilience will be
enhanced, and (3) A low-carbon economy transition is enabled.

To ensure that these are realized, the government is set to safeguard cross-sectoral convergence and implement a comprehensive risk management approach to
address the adverse consequences posed by climate change.
</item 119>

<item 120>
'We know far more about the deep ocean than the moon or Mars,' says explorer Jon Copley (Live Science: The Most Interesting Articles, 2023-09-28T11:01:16+00:00)
When water is warmer, the metabolism of things living in the water runs faster and they use up oxygen more quickly, so that makes the problem even worse. And
thirdly, we know that the currents carrying oxygen down to the deep ocean are weakening , because melting ice sheets are making the water fresher and blocking
the formation of dense water than sinks.

Those currents take centuries to complete their journey, which means the changes we have already made are going to carry on being felt for centuries. The deep
ocean is already on track to have 10% less oxygen overall globally than it did in preindustrial times by 2400. It's hard to predict what the knock-on effects
are going to be, but they are going to be widespread and they are coming.

SP: You dedicate much of your time to communicating deep sea science with lay audiences. Why is that so important to you?

JC: I enjoy talking to people about the deep sea because it's not somewhere we think about every day.
</item 120>

<item 121>
10 scorching-hot discoveries made about the sun in 2023 (Live Science: The Most Interesting Articles, 2023-12-24T14:00:00+00:00)
The sun is smaller than we realized

The sun may not be quite as big as we thought. (Image credit: EVE, and HMI science NASA/SDO and the AIA, teams)

The outer edge of the sun's atmosphere, or corona, does not extend out quite as far as we previously thought , a study published in November revealed.

Until recently, the best way to measure the sun's corona was to observe it during a solar eclipse when it becomes clearly visible around the moon. But new
technologies have allowed scientists to measure the oscillations, or waves, that travel through the corona. These waves do not travel quite as far as expected.

The difference between the new findings and previous estimates is relatively small: The sun is likely somewhere between 0.03% and 0.07% smaller than we thought.
However, scientists say this could make a big difference in how we study our star.
</item 121>

<item 122>
Bringing aqueous rechargeable zinc iodine batteries to the mainstream energy market (Advanced Science News, 2023-09-26T11:50:40+00:00)
One of the major drawbacks of these lithium-ion batteries is the inherent risk of burning or even explosion as the result of thermal runaway, with overheated
lithium-ion batteries deemed responsible for a number of fires in the past.

A possibility with zinc

One potential substitute for lithium-ion batteries are rechargeable zinc iodine batteries , which have the advantage of being safer, costing less, and being
more friendly to the environment than lithium alternatives.

However, zinc iodine batteries are not perfect. Composed of an negative iodine electrode and a positive zinc electrode , these batteries suffer from issues like
lower energy output compared to commercial non-aqueous lithium batteries and the growth of zinc dendrites on the anodes — projections of material that build on
electrodes and short batteries when they cross from one electrode to another — as well as the corrosion of the zinc anode that result in reduced efficiency and
even short-circuiting.
</item 122>

<item 123>
'We know far more about the deep ocean than the moon or Mars,' says explorer Jon Copley (Live Science: The Most Interesting Articles, 2023-09-28T11:01:16+00:00)
The deep sea has become a "realm of myth and darkness," says ocean explorer Jon Copley. (Image credit: inusuke via Getty Images)

Ocean explorer Jon Copley has completed dozens of dives to the darkest corners of the deep sea. Yet he is still amazed every time he encounters the strange life
forms that thrive there. Over the past 25 years, Copley has traveled to the world's deepest hydrothermal vents , to Antarctica's icy "midnight zone" and to
spectacular undersea mountain chains across the planet.

As a professor of ocean exploration and science communication at the University of Southampton in the U.K., Copley dedicates much of his time to addressing the
myriad questions and myths surrounding the deep sea. His new book "Deep Sea: 10 Things You Should Know" (Orion Publishing, 2023) takes a fascinating look at
some of the harshest habitats on Earth.
</item 123>

<item 124>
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
</item 124>

<item 125>
How the conspiracy-fueled Epoch Times went mainstream and made millions (Hacker News, 2023-10-16T03:41:24+00:00)
A former employee of a regional Epoch Times operation who asked not to be identified because he feared retribution said that in order to send the papers to the
most likely customers, they bought lists of addresses from data brokers, specifically for conservatives aged 60 and over. And many of the new subscribers are
seniors, according to an employee’s account shared at a Falun Gong conference.

But hundreds of online complaints suggest that not all of the new customers are satisfied.

“I’ve had the terrible misfortune of being subscribed to the Epoch Times without my consent,” one reads. Another says: “I want to stop receiving Epoch Times
emails. That is all I want.”

The Epoch Times print newspaper in Augusta, Ga., in 2020. Elijah Nouvelage / Bloomberg via Getty Images file

As The Epoch Times’ marketing strategy shifted, so did the content — and by 2020, it became a megaphone for the U.S.’s most extreme right-wing stories.
</item 125>

<item 126>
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
</item 126>

<item 127>
Hitting the Books: We are the frogs in the boiling pot, it's time we started governing like it. (Engadget, 2023-10-01T14:30:34+00:00)
Published by MIT Press. Copyright © 2023. All rights reserved.

Burning hills and glowing red skies, stone-dry riverbeds, expanses of brown water engulfing tiny human rooftops. This is the setting for the twenty-first
century. What is the plot? For many of us working on climate and energy, the story of this century is about making the energy transition happen. This is when we
completely transform both energy and land use in order to avoid the most devastating impacts of climate change — or fail to.

Confronting authoritarianism is even more urgent. About four billion people, or 54 percent of the world, in ninety-five countries, live under tyranny in fully
authoritarian or competitive authoritarian regimes. The twenty-first century is also about the struggle against new and rising forms of authoritarianism.
</item 127>

<item 128>
'We know far more about the deep ocean than the moon or Mars,' says explorer Jon Copley (Live Science: The Most Interesting Articles, 2023-09-28T11:01:16+00:00)
In a video interview with Live Science, Copley described the latest discoveries and where deep sea research is heading in a warming world.

Sascha Pare: Four years ago, when I was a student sitting in your deep sea ecology lectures, you had just published your first book, "Ask an Ocean Explorer"
(Hodder & Stoughton, 2019). That book had 25 chapters, each answering a question that people commonly ask you as a deep sea biologist. What did you set out to
do in "Deep Sea: 10 Things You Should Know"?

Related: Bizarre, alien-like creature discovered deep in Atlantic Ocean has 20 gangly arms

Jon Copley: This new book answers the top 10 questions that I know people have about the deep sea and also tackles some of the myths and popular misconceptions
that we sometimes hear.
</item 128>

<item 129>
Patterns of Surface Warming Matter for Climate Sensitivity (Eos: Earth And Space Science News, 2023-10-31T12:03:09+00:00)
In other words, first, we need to improve our understanding of drivers of sea surface temperature patterns—decadal coupled variability; the pace and spatial
structure of ocean heat uptake; and forcing by aerosols, greenhouse gases, and volcanoes—as well as the relative timing of these drivers. An important goal is
to explain historical patterns quantitatively and to predict their likely future evolution. Second, we need to quantify the dependence of local and remote
top-of-the-atmosphere radiative fluxes on the magnitude, spatial scale, and sign (positive or negative) of surface temperature changes. Third, we have to
explain how ocean heat uptake and radiative feedback are connected on various timescales, both globally and regionally.

Interpreting Paleorecords Requires Caution

In the same way that the historical evolution of surface warming and the planet’s radiation budget inform Earth’s future only to a limited extent, analyses of
paleorecords for recent and deep time intervals must account for the pattern effect to be applicable to climate projections of the future.
</item 129>

<item 130>
Walks, tech and protein: how to parent your own parents (The Guardian, 2023-10-10T09:00:35+00:00)
Parenting no longer starts and stops with our children. Nor is it confined to those who have children. In a time of unrelenting change and ever-extending life,
most of us will – at some stage – find ourselves “parenting” our own parents.

Indeed, many of us – particularly those who had families later – will find ourselves simultaneously parenting our kids and our parents. In one breath we’ll be
begging our children to swap French fries for vegetables, and in the next breath we’ll be urging our parents to exchange cake for sardines. Little wonder
today’s midlifers are known as the sandwich generation.

The relentless pace of technology – accelerated by the Covid-19 pandemic – has made everything infinitely more complicated, leaving many older (and not-so-old)
people baffled and frustrated.
</item 130>

<item 131>
Hitting the Books: We are the frogs in the boiling pot, it's time we started governing like it. (Engadget, 2023-10-01T14:30:34+00:00)
Media theorist Geert Lovink reflects on a 1996 interview with John Perry Barlow, Electronic Frontier Foundation cofounder and Grateful Dead lyricist, in which
Barlow was describing how cyberspace was connecting each and every synapse of all citizens on the planet. As Lovink writes, “Apart from the so-called last
billion we’re there now. This is what we can all agree on. The corona crisis is the first Event in World History where the internet doesn’t merely play ‘a role’
— the Event coincides with the Net. There’s a deep irony to this. The virus and the network ... sigh, that’s an old trope, right?” Indeed, read through one
cultural history, it seems obvious that we would reach this point of being globally networked, and that the Internet would not just “play a role” in global
events like COVID-19 or climate change, but shape them.
</item 131>

<item 132>
La desigualdad del estrés por calor (Eos: Earth And Space Science News, 2023-09-26T12:15:35+00:00)
Mapeando la disparidad de calor

Estudios previos sobre el calor urbano han utilizado datos satelitales para estimar temperaturas de la superficie terrestre. En cambio, Chackraborty y sus
colegas evaluaron el estrés por calor utilizando el índice de calor del Servicio Nacional Meteorológico de los E.E. U.U. y el índice de humedad del Servicio
Nacional Meteorológico de Canadá (humidex), combinando la temperatura del aire y la humedad para describir mejor cómo se siente el calor. Utilizar modelos que
combinan estas variables fue una manera más certera de catalogar el estrés por calor de las ciudades estadounidenses entre 2014 y 2018.
</item 132>

<item 133>
The housing winter arrives early as existing home sales crash to Great Recession levels and the long-feared ‘deep freeze’ sets in (Fortune,
2023-10-20T20:30:29+00:00)
29. “These headwinds are causing both buyers and sellers to hold out for better circumstances.”

But with the development that home sales transactions are at their lowest level in the past 13 years coupled with century-high mortgage rates of 8%, many real
estate experts and economists aren’t hopeful that affordability constraints will let up soon.

Out of fear of losing their lower interest rates, current homeowners are resistant to putting their homes on the market, ultimately leading to the abysmal
inventory levels—leaving fewer and fewer properties exchanging hands. Indeed, more than 90% of existing-home owners are locked into mortgage rates below 6%,
Odeta Kushi, deputy chief economist at First American, previously told Fortune.

“These homeowners do not have a financial incentive to sell,” Kushi says. “The combination of reduced affordability and an even stronger rate lock-in effect
suppresses home sales because you can’t buy what’s not for sale, even if you can afford it.”
</item 133>

<item 134>
La desigualdad del estrés por calor (Eos: Earth And Space Science News, 2023-09-26T12:15:35+00:00)
This is an authorized translation of an Eos article. Esta es una traducción al español autorizada de un artículo de Eos.

Cuando cada verano temperaturas récord y domos de calor envuelven amplias zonas de los Estados Unidos, las personas experimentan estos eventos de calor extremo
de manera diferente. Aquellos que viven en vecindarios históricamente marginalizados, donde el uso de la tierra y las políticas de vivienda discriminatorias
hicieron que la segregación y el racismo florecieran, al día de hoy aún presentan mayor riesgo por las temperaturas altas y los efectos del estrés por calor en
la salud.

En un nuevo estudio publicado por One Earth, investigadores demostraron que en 481 ciudades estadounidenses el estrés por calor afecta a las personas pobres y
de color desproporcionalmente.
</item 134>

<item 135>
Gen Z just saw the worst war in Israel in 50 years break out all over the internet, but they were raised on 'disturbing images' (Fortune,
2023-10-10T20:17:09+00:00)
The “disturbing images” warning is one that Gen Z, the first fully digital native cohort, is used to encountering on their lingua franca: social media posts. On
Saturday, the Islamic militant group Hamas launched an unprecedented attack on Israel, resulting in the worst war the region has seen in 50 years. In three
days, more than 1,500 people have died on both sides, and graphic, difficult-to-watch videos have blanketed the internet—from Israeli civilians being captured,
tortured, and killed by Hamas militants, to Palestinian civilians screaming in grief, and people on both sides attending to their dead and injured among the
rubble.

If Gen Z feels like they’ve seen it all, in some ways, they have. This generation, ages 11 to 26, has already lived through numerous historic events, ranging
from a once-per-century pandemic, to the Jan. 6 insurrection—an event unseen for centuries in American politics.
</item 135>

<item 136>
Tires are saving us — and killing us, too (The Verge, 2023-11-17T13:45:00+00:00)
“What you don’t want is all these little wear particles full of all these nasty compounds settling in the environment and inside us and gradually leaching out
their toxins,” says Nick Molden, CEO of Emissions Analytics, an independent group focused on testing and data about the overall environmental impacts of
transportation.

“What you don’t want is all these little wear particles full of all these nasty compounds settling in the environment and inside us and gradually leaching out
their toxins.”

One such toxin is 6PPD-quinone. A 2020 study from the University of Washington’s Center for Urban Waters found that a dramatic decline in coho salmon
populations was the result of the toxin. The salmon have now been placed on some West Coast endangered lists.

“Shortly after birth, they were essentially going mad and dying,” Molden says. “The researchers finally linked it to this compound in tires because it was
happening after rainfall. The rainfall was washing all the accumulated tire material off the road into the harbors and into the shore.”
</item 136>

<item 137>
Consistent policy is key to unlocking the climate tech boom, but the UK’s U-turn isn’t helping (TechCrunch, 2023-10-13T17:00:20+00:00)
Then came the nadir of the last few weeks.

Last week, with the government’s already infamous U-turn on its green pledges, the nation joined in a consternated chorus with global leaders to lament the
prime minister’s short-sighted choice. Sunak has pushed back the British net-zero transition timeline by at least five years.

The first and most galling concern is, obviously, the consequences for the future of our species on this planet. The next biggest issue, currently being voiced
by leaders across industries and especially within the climate tech and climate finance sectors, is the message it sends out to those of us in the trenches
actually trying to build technology to change the world and enable a sustainable future.

That message is loud and clear: The U.K. government isn’t willing to be consistent when it comes to climate crisis response policy, which, aside from capital
and the support of nascent tech markets, is one of the most critical things anyone in our sector can hope for.
</item 137>

<item 138>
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
</item 138>

<item 139>
Patterns of Surface Warming Matter for Climate Sensitivity (Eos: Earth And Space Science News, 2023-10-31T12:03:09+00:00)
However, they also depend on the spatial pattern of surface warming: Much like applying a force uniformly over someone’s entire body will elicit a very
different reaction than tickling the soles of that person’s feet, a degree of global warming spread out evenly will cause a different radiative response than if
that same warming were concentrated in a climate sweet spot (a location where surface warming produces efficient radiative damping).

A wide variety of processes affect the evolution of surface temperature, from greenhouse gas forcing and regional aerosol forcing to natural oscillations
involving the ocean and atmosphere to the continental boundary conditions and the extent of ice sheets and sea ice. The pattern of surface temperature change
over the past 40 or so years featured a pronounced spatial structure, with some locations even cooling in spite of the global mean warming on the order of 1 K
(Figure 2, bottom left).

Fig. 2. At left is the surface and vertical structure of warming observed over the past few decades in the tropical Pacific.
</item 139>

<item 140>
The world came tantalizingly close to a deal to phase out fossil fuels (The Verge, 2023-12-13T07:27:19+00:00)
It calls for the tripling of renewable energy capacity globally by 2030, something that more than 100 countries had already pledged to do while negotiations
were taking place last week. Leading up to the conference, the world’s biggest greenhouse gas polluters — the US and China — committed to working toward that
goal together when each country’s climate envoys met in California in November.

The science is clear

There’s a lot of science underpinning these kinds of negotiations. The world, on average, is about 1.2 degrees Celsius hotter than it was before the industrial
revolution. That might not sound like much, but it’s enough to drive more devastating hurricane and wildfire seasons, and suck drought-vulnerable places dry
while displacing other communities faced with rising tides.
</item 140>

<item 141>
The world came tantalizingly close to a deal to phase out fossil fuels (The Verge, 2023-12-13T07:27:19+00:00)
What would have been a historic deal to tackle a planetary crisis slipped out of reach at the eleventh hour. Even so, climate-vulnerable countries and
environmental advocates scored some key wins with clean energy after heated climate negotiations wrapped up in the United Arab Emirates, a top oil- and
gas-producing country.

This was the closest yet that countries have gotten to striking a global deal to phase out the use of coal, oil, and gas. But the summit was arguably still a
home game for fossil fuel interests who threw their weight around the United Nations climate conference, called the 28th Conference of the Parties or COP28,
where tens of thousands of delegates and activists from nearly every nation on Earth have gathered over the past two weeks to wrangle over the future of fossil
fuels.

Now that the dust has settled, these are some of the biggest decisions made in Dubai that could determine how we power our world in the future.

The beginning of the end for fossil fuels?
</item 141>

<item 142>
Strategizing for sustainable development (Business World, 2023-11-05T11:26:10+00:00)
Inflation is partly driven by supply-side issues and the government is allocating more resources to the agriculture sector to boost production. Mr. Marcos also
mentioned that the National Government had distributed 28,000 new tools and machinery to farmers. An additional 600 km of farm-to-market roads were laid down to
support the 14 million hectares of farmland, enhancing farmer access to markets. In addition, he signed Executive Order No. 28 in May, forming the Inter-Agency
Committee on Inflation and Market Outlook, which is tasked to keep inflation within government targets and boost the economy.

ENHANCING CLIMATE RESILIENCE

While price stability and fiscal sustainability are important macroeconomic issues, environmental sustainability is increasingly gaining importance. Climate
change uncertainties and challenges need to be managed and both the Philippine government and the private sector are hard-pressed to deliver their commitments
to addressing them. Despite climate change risks, the Philippines has the opportunity to position itself as a prime destination of foreign investments against
climate change or environmental, social, and governance (ESG) investments.
</item 142>

<item 143>
Hitting the Books: We are the frogs in the boiling pot, it's time we started governing like it. (Engadget, 2023-10-01T14:30:34+00:00)
Even worse, the system is addictive, with notifications delivering hits of dopamine in a part of what historian and addiction expert David Courtwright calls
“limbic capitalism.” Society has more or less sleepwalked into this outrage-industrial complex without having a real analytic framework for understanding it.
The tech platforms and some research groups or think tanks offer up “misinformation” or “disinformation” as the framework, which present the problem as if the
problem is bad content poisoning the well, rather than the structure itself being rotten. As Evgeny Morozov has quipped, “Post-truth is to digital capitalism
what pollution is to fossil capitalism — a by-product of operations.”
</item 143>

<item 144>
'We know far more about the deep ocean than the moon or Mars,' says explorer Jon Copley (Live Science: The Most Interesting Articles, 2023-09-28T11:01:16+00:00)
How worried are you about that?

JC: I think it's great that deep sea mining has made people care more about the deep ocean, but it hasn't actually started yet and research does not support
some of the more hyperbolic headlines.

Related: More than 5,000 new species found in 'pristine' deep-sea wilderness. But they could soon be wiped out.

There's a lot of research focused on how we're going to manage mining, if it does go ahead. And there are some habitat types in the deep ocean that we don't
need to do further research on, because we know they are so vulnerable. We know that we would risk species extinction at active hydrothermal vents, for example,
because they're a tiny habitat globally — just 50 square kilometers [19 square miles] — with more than 400 animal species not found in any other habitat type.
</item 144>

<item 145>
Want to help your kids achieve their potential? This expert has some advice (The Age, 2023-12-01T18:00:00+00:00)
Now, generative AI is upending work in brand-new ways and inevitably changing the future of work and jobs yet again: “I think it’s awfully arrogant to assume
that you can tell your kids what a stable career looks like.” By directing our kids down a path that is not of their choosing, there are several likely
outcomes, Grant suggests. “I think it’s awfully arrogant to assume that you can tell your kids what a stable career looks like.” Adam Grant They fail to thrive,
or burnout because they end up in a job that is not aligned with their values, interests and skills; they resent you; or they rebel and deliberately do the
opposite. How, then, can parents support their children to achieve their potential?

Potential is not innate, it’s developed Seeing natural talent in others can make us discount our own – or our kid’s – abilities in a certain area, as can
admiring someone at their peak without considering how far they’ve come.
</item 145>

<item 146>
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
</item 146>

<item 147>
Cell phone shocker as 97% of kids use their device during school hours and beyond, says study (FOX News - Health, 2023-10-01T09:05:26+00:00)
"Take it slow and give them only what they need," Delayne recommended.

"Delay the introduction of adult online spaces and social media to [age] 16 or older, and stay involved in their digital lives just as much as you are in their
physical life."

"We interpreted this data with assistance from an advisory council of young people to understand the nuanced relationships that young people develop with their
smartphones."

She also said, "Remember that just because a kid can tap around on a device and make it do stuff doesn't mean they have all the skills they need to be unharmed
by it."

In its report, Common Sense Media said it used "software to collect data from the smartphones of a diverse group of about 11- to 17-year-olds. We then
interpreted this data with assistance from an advisory council of young people to understand the nuanced relationships that young people develop with their
smartphones."
</item 147>

<item 148>
How ego and fear fuelled the rise of artificial intelligence (The Age, 2023-12-09T18:30:00+00:00)
But eight years later, the argument between the two men seems prescient. The question of whether AI will elevate the world or destroy it – or at least inflict
grave damage – has framed an ongoing debate among Silicon Valley founders, chatbot users, academics, legislators and regulators about whether the technology
should be controlled or set free. Loading That debate has pitted some of the world’s richest men against one another: Musk, Page, Mark Zuckerberg of Meta, tech
investor Peter Thiel, Satya Nadella of Microsoft and Sam Altman of OpenAI. All have fought for a piece of the business – which one day could be worth trillions
of dollars – and the power to shape it. At the heart of this competition is a brain-stretching paradox. The people who say they are most worried about AI are
among the most determined to create it and enjoy its riches. They have justified their ambition with their strong belief that they alone can keep AI from
endangering Earth. Musk and Page stopped speaking soon after the party that summer.
</item 148>

<item 149>
Patterns of Surface Warming Matter for Climate Sensitivity (Eos: Earth And Space Science News, 2023-10-31T12:03:09+00:00)
Rugenstein, M., et al. (2020), Equilibrium climate sensitivity estimated by equilibrating climate models, Geophys. Res. Lett., 47, e2019GL083898,
https://doi.org/10.1029/2019GL083898.

Senior, C. A., and J. F. B. Mitchell (2000), The time-dependence of climate sensitivity, Geophys. Res. Lett., 27, 2,685–2,688,
https://doi.org/10.1029/2000GL011373.

Sherwood, S. C., et al. (2020), An assessment of Earth’s climate sensitivity using multiple lines of evidence, Rev. Geophys., 58, e2019RG000678,
https://doi.org/10.1029/2019RG000678.
</item 149>

<item 150>
WTF is going on at OpenAI? We have theories (TechCrunch, 2023-11-18T00:09:53+00:00)
Some CEOs get a pass on things like having kids with direct reports, but not all.

Altman also has three siblings, and his younger sister Annie has publicly accused him of abuse. We have no way of evaluating these allegations, which involve
private matters.

Our read on the board’s language in dismissing Altman, however, is that it was not a legal or personal problem that provoked the action, but a professional or
business one.

We probably won’t know the full truth on this for a long time, as the characters in the drama are likely to be NDA’ed up. Per various whispers and leaks, an
all-hands meeting about the situation this afternoon didn’t produce any revelations beyond banal reassurances that the company is fine and they’ll get a fresh
CEO soon. Expect to hear a lot of rumors before we hear the real thing.
</item 150>

<item 151>
New ultrathin materials can pull climate-warming CO2 from the air (Science News For Students, 2023-12-15T11:30:00+00:00)
These materials are harder to make than MXenes. So most research on them has been done with math or computer models. But MBenes could have unique mechanical and
electrical traits, Ozkan’s team finds. And those just might help them last through many, many cycles of CO 2 capture and release.

Each year, human activities spew tens of billions of tons of CO 2 into the air. That’s equivalent to the weight of tens of billions of elephants. Carbon
absorbers, including MXenes or MBenes, can’t catch it all. As such, they’re never going to replace the need for reducing emissions of CO 2 and other greenhouse
gases.

Still, given the urgency of climate change, even a quick or partial fix — such as carbon capture — can’t be ignored. “At this point in time,” says Persson, “we
need to look at all the possible solutions.” And MXene-like materials are emerging as potentially important candidates.
</item 151>

<item 152>
10 scorching-hot discoveries made about the sun in 2023 (Live Science: The Most Interesting Articles, 2023-12-24T14:00:00+00:00)
Back when the current solar cycle began in 2019, forecasts from space weather scientists suggested that the solar maximum would arrive sometime from 2025 onward
and be relatively weak compared to past solar cycles. However, numerous warning signs early in the year, including rising sunspot numbers , powerful X-class
solar flares and changes in Earth's upper atmosphere , hinted that the solar cycle was not progressing as expected.

In June, Live Science published an exclusive, in-depth feature on the upcoming solar maximum, which revealed that the explosive peak would likely arrive by 2024
and be more active than the initial forecast suggested. And in October, space weather scientists released an updated forecast for the current solar cycle, which
is more in line with what experts told Live Science.

When solar maximum does arrive, we can expect to be bombarded with more solar storms, which will result in frequent auroral displays , radio blackouts,
potential satellite problems and disruptions to the migration patterns of some animals .
</item 152>

<item 153>
Fast fashion retailer ASOS struggles to engage consumers as company losses balloon (The Independent - Life and Style, 2023-11-01T15:36:20+00:00)
“So curated collections and recommendations based on user input may be one of the changes they eventually look at.”

ASOS, which originally stood for As Seen On Screen, initially started trading with the tagline “Buy what you see on film and TV” as it exclusively sold
imitations of clothing worn by celebrities. That business model quickly expanded away from the world of replica products: ASOS now offers 850 affordable to
mid-range high-street brands and ships to 196 countries.

But the company is also now tackling a debt issue, with net debt including leases now at £648.5m, up from £533m the year before. Analysts predict that the
online fashion site may need to raise quick cash soon – potentially through the rumoured sale of its Topshop brand, which ASOS acquired when the Arcadia Group
went bust in 2021 and closed Topshop’s bricks and mortar stores.
</item 153>

<item 154>
Alexis Ohanian says he’s a ‘techno optimist,’ despite social media’s impact on society (TechCrunch, 2023-10-31T17:21:47+00:00)
It won’t always be right, though. But it becomes the epicenter of where the conversation is. And then I’ll think what percentage of our population really wants
to earnestly take the breath and say, let me stop doomscrolling, and let me just wait until people can do the work, synthesize it and then help me react?” he
continued.

“We are also so plugged into all these storylines, whether it’s from traditional media, whether it’s from user-generated — someone on their phone, you know,
posting to a Telegram group. We are overwhelmed and overloaded, and it’s unfortunately appealing to the worst parts of a lot of our instincts,” Ohanian added.

In part, some of the issues around how social media platforms developed had to do with how the companies were originally developed. Ohanian, for example, shared
that Reddit grew out of his running of a forum site in college, when he believed that online community felt as real as offline.
</item 154>

<item 155>
The shipping industry’s boom-and-bust cycle is so severe carriers face going from bumper profits to losing money in the space of a few years: 'I'm certainly
concerned' (Fortune, 2023-11-12T17:51:37+00:00)
Consumers gearing up to buy the latest imported appliances, clothes or electronic gadgets this holiday season might want to spare a thought for the companies
that will struggle to make money for the next few years hauling products across the ocean.

That’s because the container shipping industry, cast as the Grinch that spoiled Christmas over the past two years with record-high freight rates and slow
deliveries, is returning to its pre-pandemic place in the corporate world: perennial underachiever Charlie Brown.

The biggest carriers posted net income totaling $364 billion in 2021 and 2022, according to figures compiled by industry veteran John McCown, after a decade of
scant profits. They’ll likely drift back into the red this quarter as the rates they charge fall below costs and look to stay there for the foreseeable future.
</item 155>

<item 156>
A scientist reckons with climate grief (Yahoo News, 2023-12-24T13:06:02+00:00)
“Everything is already spinning out of control,” said Sarah Wilcox-Hughes, dismayed.

Kalmus opened up to the table. He’d been procrastinating for months on finishing the research and he was running into his “psychological limitations.” He felt
he was letting the planet down.

“Anyone want to rub Peter’s shoulders as he writes?” Ethan said.

Later, Kalmus relayed a recent, gloomy conversation with a fellow scientist.

“The Amazon is probably past its tipping point,” Kalmus said. “And I can’t believe that it happened during my lifetime.”

Peter Kalmus sits with his son Zane on a porch swing at the Possibility Alliance. (Evan Bush / NBC News)

Crickets trilled. Roosters crowed. A tear dripped down Ethan’s cheek.
</item 156>

<item 157>
Want to help your kids achieve their potential? This expert has some advice (The Age, 2023-12-01T18:00:00+00:00)
“Parents may well push their kids in directions that seem to be really practical, but don’t know what employers actually value,” says Grant. “There’s such a
premium on the character skills or what some people call soft skills or behavioural skills: communication, teamwork, leadership.” Soft skills, a term that
originated in the 1960s from US Army psychologists tasked with developing proficiency in soldiers beyond the literal “hard skills” of working with weapons and
machines, are becoming increasingly important in a world where technology may replace other jobs. Adam Grant has advice for parents who want to help their kids
reach their potential. Grant recounts chatting with a “very influential person in tech”, who told Grant it was impossible to plan a career more than a couple of
years ahead – when he graduated from university, the likes of Mark Zuckerberg and Elon Musk hadn’t yet finished school. “We couldn’t predict what kinds of
companies were going to exist, and we didn’t know what kinds of jobs were going to exist,” he says.
</item 157>

<item 158>
‘Zoom fatigue’ is common struggle for remote workers. Here’s how to handle it, according to experts (FOX News - Health, 2023-12-01T11:25:35+00:00)
Attending meetings in pajama bottoms might seem like a job perk, but some remote workers have found that videoconferencing for work isn’t all it’s cracked up to
be.

In the years since the COVID pandemic triggered a spike in telecommuting, many have complained of so-called "Zoom fatigue."

Thought to be coined by Stanford University professor Jeremy Bailenson, the term refers to a level of exhaustion that comes with interacting with others on
camera all throughout the day.

REMOTE WORKERS RESIST MONDAY OFFICE HOURS, BUT BUILDING 'ORGANIZATIONAL CULTURE' IS KEY, SAYS EXECUTIVE

Dr. Kyle Elliott, a tech career coach in San Francisco, defines Zoom fatigue as "incessant tiredness or lack of energy as a result of spending a large quantity
of time on Zoom."

Additional symptoms can include physical tension (including headaches, eye strain and stiffness), moodiness, a sense of disengagement or difficulty
concentrating, according to Dr.
</item 158>

<item 159>
La desigualdad del estrés por calor (Eos: Earth And Space Science News, 2023-09-26T12:15:35+00:00)
En la década de 1930, el gobierno de los Estados Unidos calificó a los vecindarios según su capacidad de inversión. Muchos de los vecindarios que albergaban
poblaciones pobres y minoritarias, especialmente de residentes negros y afroamericanos, fueron considerados inversiones mas riesgosas y, por lo tanto,
recibieron menos fondos para desarrollo y programas de vivienda. Hoy día, estos vecindarios marginalizados sufren condiciones ambientales mucho peores que otras
partes de sus respectivas ciudades. Tienen menos cubierta de árboles y experimentan temperaturas superficiales mayores que vecindarios que originalmente no
fueron marginalizados.

Las disparidades eran penetrantes, dijo Chakraborty. Los vecindarios marginalizados, generalmente calificados con una “D” por prestamistas, tenían un índice de
calor mayor comparado con aquellos que eran calificados con una “A”.
</item 159>

<item 160>
Dropout’s dropping CollegeHumor on its 5th anniversary — here’s why and what the future holds (Polygon, 2023-09-26T17:35:00+00:00)
What were the hurdles we don’t hear about because getting dumped by your parent company and the onset of the COVID-19 pandemic overshadow them?

Mulligan: Susana, every day I awaken and am hurled Wallace and Gromit-style out of my bed into another day of making content and telling stories and doing the
stuff we get to do at Dropout. Being asked what our strategy was — I think Sam is much better, writ large, at top-down, bird’s-eye strategic oversight than I
am.

Reich: Zooming out is what you’re saying, I’m good at zooming out?

Mulligan: You’re great at zooming out. Asking me what our strategy was is sort of like — Susana, you’ve pulled up alongside a man sprinting from a bear, and are
like, What was the thought process behind going left at that tree back there? And I’m like [unintelligible gasps]. That’s the headspace that I operate from.
</item 160>

<item 161>
Israel's blockade of Gaza means that a region the size of Philadelphia faces a real risk of starvation, says Peace Studies scholar (Fortune,
2023-10-13T19:50:48+00:00)
International aid groups are warning that they cannot deliver food and other basic services to people in the Gaza Strip and that a “dire” humanitarian crisis is
set to worsen.

International aid groups provide food and other means of support to about 63% of people in Gaza.

Israel stopped allowing deliveries of food, fuel and other supplies to Gaza’s 2.3 million residents on Oct. 10, 2023, and is reportedly preparing for a ground
invasion.

On Oct. 12, 2023, Israel warned 1.1 million Gaza residents in the northern section of the enclave to leave for the southern region, in advance of a potential
ground invasion.

I am a scholar of peace and conflict economics and a former World Bank consultant, including during the 2014 war between Hamas and Israel.
</item 161>

<item 162>
A scientist reckons with climate grief (Yahoo News, 2023-12-24T13:06:02+00:00)
One in 10 reported feeling symptoms of anxiety or depression over climate change.

No place is safe

To Kalmus, the best answer he’s found has been to channel his frustrations into protest and civil disobedience, finding community and purpose at the Mountain
Valley Pipeline protests and on the streets of New York City during its Climate Week. Outside of meditation, speaking his mind at these events has been the best
antidote to his climate despair.

When he earned his first arrest, by chaining himself to a bank in Los Angeles last year, he finally felt acknowledged.

climate scientist arrest (Courtesy Brian Emerson/Climate Ad Project)

“It was a good combination of risk and sort of communicating emotional truth. So I was able to dig really deep, and say exactly how I felt in the moment,” he
said.

His outburst went viral. His employer, NASA, sent him a letter expressing concern over his two arrests, he says.

(“I’m speaking on my own behalf and that has to be super clear,” he said in an interview. “Not as a NASA climate scientist.
</item 162>

<item 163>
Tires are saving us — and killing us, too (The Verge, 2023-11-17T13:45:00+00:00)
Part of / We only get one planet

Tires are the most important safety component on a car, yet there’s increasing research that they’re doing a good deal of harm, too. Slowly, surely, one mote of
black dust at a time, tires are leaving their mark on the environment.

According to researchers at Imperial College London, our cars and trucks emit 6 million tons of tire wear particles every year, transportation detritus that
goes into the air, the land, and the water. That’s a massive figure that ignores the nearly 250 million tires that are disposed of annually in North America,
roughly half of which are burned.

It’s a depressing state of affairs, but there is room for optimism. Every major tire manufacturer globally is raising its game — not only in terms of
performance in the face of bigger, heavier electric cars but also in terms of environmental impact. Renewable materials are finding their way into modern tires,
and there’s even greener rubber on the horizon, too.
</item 163>

<item 164>
A scientist reckons with climate grief (Yahoo News, 2023-12-24T13:06:02+00:00)
Months later, after returning “kicking and screaming” to the “quote-unquote real world,” Kalmus was planning a return trip to the Possibility Alliance over the
winter holidays.

He was still mulling why the Possibility Alliance’s “low energy” lifestyle had felt so meaningful and what was missing from modern life.

Ethan Hughes his goats out to

“Everything is too fast,” Kalmus said. “It’s obvious to a lot of people, but it’s a new revelation to me. There’s nothing more important in life than
relationships.”

This article was originally published on NBCNews.com
</item 164>

<item 165>
Palestine’s growing tech industry has been literally blown apart by Israel’s war on Hamas (TechCrunch, 2023-10-14T07:46:27+00:00)
Last time I was in Gaza a year ago, almost everyone I talked to asked me how they could get a job and leave Gaza. They were worried about more bombings and
wanted to bring their children up in a place without such a high risk. These people just want to live normal lives.”

Those who are living in the West Bank say the activity in Gaza has had an inevitable impact.

“For a Palestinian young woman like me living in the West Bank, I can confirm that there has been a noticeable freeze in terms of activity,” said Leen Abubaker
of Flow Accelerator and co-founder at Sawaed19. “Tech companies are either operating on a very limited scale, with employees struggling to reach their offices
in the West Bank due to unsafe roads blocked by Israeli occupation forces and settlers, or they have been forced out of business entirely in Gaza.”
</item 165>

<item 166>
Consistent policy is key to unlocking the climate tech boom, but the UK’s U-turn isn’t helping (TechCrunch, 2023-10-13T17:00:20+00:00)
If giants like Ford are feeling the frustration, imagine the mood at a small green tech startup.

So what’s the play? How can the government support those striving against an increasingly insecure (and insincere) backdrop?

The response of any tech company impacted by last week’s news surely has to be this.

First, we need a consistent macroeconomic policy. This has a major impact on startups raising and deploying capital into climate R&D. The global economic
contraction has made it difficult for these businesses to raise any money. Overall approaches to the economy have trickle-down effects on how we, as businesses,
make money and run our operations. Right down to salaries, which alone are hard to keep up with inflation-based pay rises.

The second is a consistent tax policy. One of the most critical things for startups is research and development (R&D) tax credits.
</item 166>

<item 167>
New ultrathin materials can pull climate-warming CO2 from the air (Science News For Students, 2023-12-15T11:30:00+00:00)
Under a microscope, they look like loose sheets of paper. MXenes become easier to work with when scientists add this powder to water, creating an ink, says
Anupma Thakur. She’s a materials scientist that Purdue University in West Lafayette, Ind.

Mihri Ozkan, an engineer at the University of California, Riverside, is the lead author of the new study showing that certain MXenes can act like carbon-dioxide
sponges. These nano-scale sheets can sop up that climate-warming gas from the air. UC Riverside

As ink, Thakur adds, scientists can simply paint MXenes onto desired surfaces, such as fabric, plastic or glass. Or, if a thick enough coat of MXene paint is
peeled carefully off a surface, it can even become a free-standing sheet.

When toughened with polymers, MXene films can durably separate CO 2 from exhaust gas.
</item 167>

<item 168>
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
</item 168>

<item 169>
Gen Z just saw the worst war in Israel in 50 years break out all over the internet, but they were raised on 'disturbing images' (Fortune,
2023-10-10T20:17:09+00:00)
6 insurrection—an event unseen for centuries in American politics. Then there’s the first major European ground war since World War II in Ukraine, not to
mention market crashes in 2008 and 2020 that recall the Great Depression itself. As the first digitally native generation, Gen Z is experiencing it all through
videos, images, and articles online, which is shaping their mental health, workplace attitudes, and financial habits in visible ways.

It’s no wonder, this Gen Z reporter notes, that 46% of young workers ages 18 to 26 say that they are regularly so distraught over what is happening in the news
that they are unable to function at work, according to a 2023 Edelman report. By comparison, 38% of millennials, 24% of Gen Xers, and 19% of baby boomers and
older generations say the same.

Everything about their behavior communicates that Gen Z is just not okay with it.
</item 169>

<item 170>
'They seemed primed to take over': How the Great Dying doomed the 'beast tooth' and set the stage for the dawn of the dinosaurs (Live Science: The Most
Interesting Articles, 2023-10-01T08:00:25+00:00)
It was already difficult for maritime moisture to penetrate deep into the center of the continent. Rapid greenhouse warming made it even hotter and drier,
according both to climate model simulations of the end of the Permian and analyses of the fossil river deposits from Pangean floodplains. The sudden drying
would have led to the massive die-off of the tenuous, moisture-dependent forests that had arisen over the course of the Paleozoic. That meant less burial of
organic matter on land, assisted perhaps by decreased carbon export to the deep oceans due to a collapsing marine food web. Atmospheric oxygen levels appear to
have dropped precipitously as a result, reaching concentrations as low as 15% at the P-T boundary.

Plummeting oxygen levels helped dinosaurs become the dominant group on Earth. (Image credit: Roger Harris/SPL/Getty Images)

The drop in oxygen was a further contributor to the mass die-off.
</item 170>

<item 171>
What about the Mediterranean lifestyle reduces mortality? Scientists find out (Advanced Science News, 2023-09-26T09:49:27+00:00)
DOI: 10.1016/j.mayocp.2023.05.031

Feature image credit: Brooke Lark on Unsplash
</item 171>

<item 172>
Israel’s startup ecosystem: down but not out (TechCrunch, 2023-10-13T19:10:07+00:00)
Making sure everyone is OK

The founders and operators that we spoke to stressed after they ensured the safety of their teams, they have gingerly started to approach how to resume work.
It’s not a simple formula.

“Currently, the emphasis is on finding a balance between supporting Israeli team members, some of whom want to keep working to clear their minds a little from
what’s happening, and some who cannot even think of working,” Omer Davidi, CEO & co-founder, BeeHero, an Israeli agritech startup, told TechCrunch. “The
priority is to focus on core company operations, especially in the short term, as we await a clearer understanding of the unfolding situation,” Davidi said.

Yonatan Cohen, co-founder and CTO of Quantum Machines, says that the war is clearly affecting people, but they are returning to work. “I can’t deny that we all
had trouble concentrating on work during the first few days of the war, ” he said.
</item 172>

<item 173>
Fast fashion retailer ASOS struggles to engage consumers as company losses balloon (The Independent - Life and Style, 2023-11-01T15:36:20+00:00)
In 2022, it was the most-googled fashion brand in the world and made a reported £18.9bn in revenue, suggesting that fast fashion is not falling out of favour
with consumers who want to find entire outfits on a budget.
</item 173>

<item 174>
Consistent policy is key to unlocking the climate tech boom, but the UK’s U-turn isn’t helping (TechCrunch, 2023-10-13T17:00:20+00:00)
People will lose jobs. And action, alas, will be further delayed.

In the end, it’s simple: Inconsistency breeds uncertainty. So give us consistency. It is possible for our sector to succeed in spite of bad policies. But to
thrive, we need consistent resolutions and behavior from a government that actually cares about leading in this critical fight. Given the colossal stakes, which
were at least recently taken seriously, is that really asking too much?
</item 174>

<item 175>
Buckle up for more ‘turbulence’ in the housing market, BofA says—it’s a housing recession, 1980s style (Fortune, 2023-10-06T20:05:26+00:00)
This article has been updated to correct a mistaken term used to refer to Jeseo Park. We regret the error.
</item 175>

<item 176>
La desigualdad del estrés por calor (Eos: Earth And Space Science News, 2023-09-26T12:15:35+00:00)
“Zonas con menos árboles en las calles, menos acceso a espacios verdes—Allí es donde se comienza a ver el legado de la desinversión y el racismo institucional
que ha entrado en juego”.

“Zonas con menos árboles en las calles, menos acceso a espacios verdes—Allí es donde se comienza a ver el legado de la desinversión y el racismo institucional
que ha entrado en juego”, dijo Lara Whitely Binder, gerente del programa de preparación climática del condado de King County, Washington, quien no estuvo
involucrada en la investigación.

Debido a que el clima está cambiando y avanzando, de ahora en adelante las ciudades deben prepararse para veranos más calientes y olas de calor mortales más
frecuentes usando distintos medios, tanto en los interiores como al aire libre.
</item 176>

<item 177>
The people who ruined the internet (The Verge, 2023-11-01T13:00:00+00:00)
Ray reassured me that I was not crazy. Google results today do feel different from how they felt just five or six years ago for two major reasons. The first was
Google’s response to the disinformation panic around the 2016 election, which involved questioning the notion that the most reliable information could be chosen
by a form of popularity, meaning how many links a site received from other sites. As a result, the algorithm seemed to change its approach to links, especially
when it came to news and sites offering legal, financial, or health advice, and instead paid more attention to what Google came to call E-E-A-T: experience,
expertise, authoritativeness, and trustworthiness.

“E-E-A-T has had a pretty big impact on what types of results you see,” Ray told me. She’s done extensive (and fascinating) research around how certain sites
have fared under these new guidelines: Urban Dictionary, down! Mayo Clinic, up! Some people consider EEAT part of what’s making results better than ever.
</item 177>

<item 178>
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
</item 178>

<item 179>
A scientist reckons with climate grief (Yahoo News, 2023-12-24T13:06:02+00:00)
Kalmus, trailed by a reporter, buzzed around the homestead like a giddy kid, hiking back and forth to a home in an eco-village near the Possibility Alliance
where he was living and working on his research. He tramped down a forest trail in bare feet, paused work for a midday dip in a shady stream and never changed
his T-shirt.

He ground his coffee with a mortar and pestle, thumbed through a book of Enneagram personality types on the porch with his son Zane and listened to Ethan’s
stories about sailing across the Atlantic in a cargo ship to avoid the carbon emissions of flying.

“I feel met by Peter,” Sarah Wilcox-Hughes said of Kalmus. “I don’t feel like there are many people prioritizing the needs of the planet as he is and we are.”

Kalmus found life in Belfast, and at the Possibility Alliance, slower, richer and more connected to the natural world.
</item 179>

<item 180>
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
</item 180>

<item 181>
‘Zoom fatigue’ is common struggle for remote workers. Here’s how to handle it, according to experts (FOX News - Health, 2023-12-01T11:25:35+00:00)
Julia Corcoran, a licensed clinical psychologist and board-certified coach, who is currently serving as the director of clinical strategy and experience at
Modern Health in San Francisco.

The challenge isn’t exclusive to Zoom; other videoconferencing platforms can have the same effect.

The pandemic's effect

With the COVID-19 pandemic, Zoom and other videoconferencing platforms "exploded in popularity," said Dr. Carl Nassar, PhD, a professional counselor based in
Denver, Colorado.

"We all found ourselves at home looking at the people we worked with, the people we went out for drinks with and the people in our extended family on a computer
screen," he told Fox News Digital.

WORKERS FIRED ON ZOOM: HERE'S HOW TO NAVIGATE A 'DEVASTATING' EXPERIENCE AND COME OUT ON THE OTHER SIDE

"Our work went virtual, our social life went virtual, our doctors' appointments went virtual, and even our intimate relationships sometimes went virtual," he
said.
</item 181>

<item 182>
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
</item 182>

<item 183>
'They seemed primed to take over': How the Great Dying doomed the 'beast tooth' and set the stage for the dawn of the dinosaurs (Live Science: The Most
Interesting Articles, 2023-10-01T08:00:25+00:00)
Inostrancevia is a genus from the extinct group Theriodontia that appeared during the Middle Permian. (Image credit: Stocktrek Images/Getty Images)

The excerpt below is taken from "Our Fragile Moment: How Lessons from Earth's Past Can Help Us Survive the Climate Crisis" (Hachette Book Group, 2023), by
Michael Mann. It looks at how climate change following the Cambrian explosion caused the biggest mass extinction on Earth — dooming the creatures set to
dominate and set the stage for dinosaurs to rule.

The mechanisms that can freeze the planet, as was the case with Snowball Earth can also lead to inhospitably hot climates, when enough carbon dioxide enters the
atmosphere. Arguably the greatest extinction event of all time — called the Great Dying — appears to have resulted, at least in part, from a massive
heat-inducing release of carbon into the atmosphere 250 million years ago.
</item 183>

<item 184>
The shipping industry’s boom-and-bust cycle is so severe carriers face going from bumper profits to losing money in the space of a few years: 'I'm certainly
concerned' (Fortune, 2023-11-12T17:51:37+00:00)
“Price wars after a while hurt not only those who start them but everyone.”

Read More: Shipping Giant CMA CGM Warns Against Price War as Profit Plunges

Such concern stems from a combination of economic forces: Goods demand is returning to pre-pandemic levels just as supply is rising in the form of new, bigger
ships. It can take two to three years to build a container ship, which typically operate for about 25 years. So timing their launch and retirement with the ebbs
and flows of the business cycle is inherently difficult.

To manage capacity in the short term, the main tools at the carriers’ disposal are canceling individual voyages or suspending services entirely on trade lanes
where demand is weak. In prolonged slumps they can also let charter contracts expire, idle some ships or sell old ones in the scrap steel market.

Kovatchev said what’s emerging is a standoff between the strong and the weak.
</item 184>

<item 185>
New ultrathin materials can pull climate-warming CO2 from the air (Science News For Students, 2023-12-15T11:30:00+00:00)
These liquids can be used as fuels to reduce people’s reliance on newly mined fossil fuels, which add new CO 2 to the atmosphere. Or, better yet, these liquids
can be stored somewhere to keep their carbon out of the air for good.

This diagram (cropped for clarity) shows how a dry MXene (upper left) or wet one (lower left) appear to capture and store carbon dioxide molecules (trio of
black and red atoms) within its structure (in right version of each MXene). M. Ozkan et al/Chem. Oct. 4, 2023 ( CC BY 4.0 DEED

Challenges ahead

Since they’re still fairly new, MXenes today are only used in research. Scientists have to iron out some kinks before these will be ready for use in the real
world. And that will take several years, at least.

One weakness of MXenes is that they can break down and transform into other solids called oxides in the presence of oxygen.
</item 185>

<item 186>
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
</item 186>

<item 187>
'We know far more about the deep ocean than the moon or Mars,' says explorer Jon Copley (Live Science: The Most Interesting Articles, 2023-09-28T11:01:16+00:00)
The shorter format is an opportunity to focus and update the information — there have been quite a few discoveries in lots of different aspects of deep sea
biology since I wrote "Ask an Ocean Explorer."

We know far more about the deep ocean and its inhabitants than about the moon or Mars, says Jon Copley. (Image credit: Giordano Cipriani via Getty Images)

SP: Research has made great strides in recent years, I'm sure. What are some of the most exciting, new discoveries you discuss in the book?

JC: We're finding out a lot more about how deep sea animals interact with each other and their environment. An area where we've seen a lot of interesting papers
over the past five years has been in sensory ecology — realizing how animals perceive their environment, how they respond to that, how they avoid being seen by
predators... It was nice to bring some of those together in a couple of the chapters.
</item 187>

<item 188>
Tires are saving us — and killing us, too (The Verge, 2023-11-17T13:45:00+00:00)
“For the next five years, if you want to sell tires in California, you need to go through the process of either eliminating 6PPD, or at least properly
researching the alternatives,” Molden says.

“We are collaborating with researchers and other scientists to better understand this transformation product, fill knowledge gaps, and determine next steps,”
says Helsel.

Other initiatives are coming to limit overall tire emissions, including the upcoming Euro 7 regulations, which put caps on tire wear particles as well as other
emissions.

That seems like progress, but Emissions Analytics’ Molden isn’t so sure: “The reason I’m worried about that is I’m sure you can reduce that wear mass, but if
you do that by making the compound more toxic, you could actually make the environmental impact worse.”

“You could actually make the environmental impact worse.”

That could be akin to increasing a car’s fuel efficiency by switching to leaded fuel.

Molden believes that what’s needed is better understanding.
</item 188>

<item 189>
Consistent policy is key to unlocking the climate tech boom, but the UK’s U-turn isn’t helping (TechCrunch, 2023-10-13T17:00:20+00:00)
One of the most critical things for startups is research and development (R&D) tax credits. This was a lifeline that gave small, research-intensive companies
months of budget runway every year, as it effectively saw them get a third of the money spent in R&D back. The government announced it would be scrapping that
last year, and it is only thanks to a lobbying effort spearheaded by the Startup Coalition that, at the last minute, a portion of that tax credit was able to be
preserved.

Which leads to the third and most important point: A consistent climate policy. The impact of not having one is playing out in real time, right now. Sunak’s
public U-turn doesn’t just undermine science and play into the hands of the climate skeptics. It also plows headlong into the future of any climate tech company
whose launch plans have to be aligned around decarbonization timelines. This will damage economic confidence. People will lose jobs. And action, alas, will be
further delayed.
</item 189>

<item 190>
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
</item 190>

<item 191>
Cell phone shocker as 97% of kids use their device during school hours and beyond, says study (FOX News - Health, 2023-10-01T09:05:26+00:00)
Licensed clinical social worker Jennifer Kelman in Boca Raton, Florida — who provides expert advice on the Justanswer platform and was not involved in the study
— shared some of the negative repercussions of kids spending large amounts of time on their phones.

"They lose the ability to have face-to-face interactions, and to converse and connect with others," she said in an interview with Fox News Digital.

"The phones and all the apps aren’t real-life interactions, and there is beauty in connecting with others face-to-face that is lost," Kelman went on.

Kids also lose out on developing problem-solving skills, since they aren't typically tasked with negotiating "tough spaces" or navigating human challenges, the
expert added.

BACK TO SCHOOL: TIPS FOR HOMESCHOOLING THE KIDS AS MORE PARENTS DITCH CLASSROOMS

"The more apps we use, the more likely it is that we lose parts of ourselves, our confidence and self-esteem," said Kelman.
</item 191>

<item 192>
The shipping industry’s boom-and-bust cycle is so severe carriers face going from bumper profits to losing money in the space of a few years: 'I'm certainly
concerned' (Fortune, 2023-11-12T17:51:37+00:00)
Kovatchev said what’s emerging is a standoff between the strong and the weak. “The bigger companies such as Maersk and Hapag-Lloyd have the cash to wait and
focus on cost-cutting, as opposed to aggressive capacity reductions — for now,” he said. “It all boils down to supply, demand and who will blink first.”

Of course, the flipside of shipping’s pain are lower costs for the manufacturers and retailers that own the cargo being transported, which ultimately helps
central bankers tasked with bringing down still-elevated inflation across many developed economies.

“A couple years ago, it was double-digit inflation in goods prices and maybe a 4% or 5% increase in services,” said Phil Levy, chief economist at Flexport Inc.,
a San Francisco-based digital freight-forwarding company. “To the extent you were getting inflationary pressure from goods, or in a very tight goods market —
that has disappeared.”
</item 192>

<item 193>
A scientist reckons with climate grief (Yahoo News, 2023-12-24T13:06:02+00:00)
BELFAST, Maine — How does it feel to be a climate scientist in 2023?

Let’s set the scene. Hundreds of picnickers are sprawled across a lawn speckled with colorful blankets. Yachts bob in the bay. Guitars blare, children wrestle
and dancers twirl across a concert lawn in the golden glow of a dying summer night.

It’s a picture-perfect August evening for the seaside town of Belfast’s “Summer Nights” concert series.

Off to the side, Peter Kalmus sits alone. His eyes are closed. His toes are tucked beneath his body. He’s catching an occasional side-eye from onlookers.

“When I’m meditating, I don’t feel anxious,” Kalmus later says, explaining that he strives for two hours of meditation a day to keep his climate anxiety at bay.
Otherwise, “it’s completely overwhelming.”

Many of us avoid thinking too deeply about the worst scenarios of climate change. He is fixated on them.
</item 193>

<item 194>
What’s up with Tesla’s Cybertruck? Everything to know about much-hyped electric pickup (TechCrunch, 2023-11-30T12:05:46+00:00)
This isn’t a Silverado.

Is the Cybertruck good for the climate?

Generally speaking, electric vehicles are better for the climate than their gas-guzzling counterparts, because they don’t have tailpipe emissions. Still, all
cars are pollutive. That includes consumer EVs, since they require lithium, release tire particles into the air and demand more energy than more efficient means
of getting around, such as public transit, cycling and walking. Battery material mining is also linked to worker exploitation.

What about the Cybertruck’s size? Experts have raised red flags over the ballooning size and weight of vehicles in the U.S. Extra-large vehicles typically
require more energy, and thus more battery materials, which drives up their environmental cost. As far as collisions go, bigger and heavier vehicles are less
safe for everyone around them, especially pedestrians.

Among EVs, vehicles with smaller batteries are generally better for the environment.
</item 194>

<item 195>
The people who ruined the internet (The Verge, 2023-11-01T13:00:00+00:00)
Were all of us wrong? Or engulfed in some kind of Baader–Meinhof frequency bias delusion? Had I been researching a nonexistent problem? Were Google results
actually amazing? Truly, I had lost the plot. Was the premise of this piece completely off? Was I the asshole who deserved to be attacked by an alligator?

I began to worry all the people who were mad about search results were upset about something that had nothing to do with metrics and everything to do with
feelings and ~vibes~ and a universal, non-Google-specific resentment and rage about how the internet has made our lives so much worse in so many ways, dividing
us and deceiving us and provoking us and making us sadder and lonelier. Decades of American optimism about the wonderful potential of technology, from the Moon
landing to personal computers to the iPhone, had finally, in the last few years, broken down into comprehensive chagrin at the petty, pathetic, and violent
world enabled by our devices. Was all that really Google’s fault?
</item 195>

<item 196>
Consistent policy is key to unlocking the climate tech boom, but the UK’s U-turn isn’t helping (TechCrunch, 2023-10-13T17:00:20+00:00)
because it offers the best possible place to make their vision happen.” Unless his long-term vision was only meant to last until the end of the summer, for
entrepreneurs, innovators and businesses to thrive and unlock the economic potential that comes from creating new industries, we need a consistent approach from
the government.

We have enormous fiscal potential. Within the U.K. climate tech community, we are working to create high-paying jobs and value for investors across just about
every asset class. And collectively — hell, individually — our solutions could genuinely change the world.

Of course, this is the common cause we should be united around. Our company is trying to move industry away from a reliance on fossil fuels to make chemicals,
among other things. But the impact of these political spasms and contradictions in our climate commitments has on, say, an EV battery business — which has just
seen the market demand for its output slide down the road by five years — isn’t hard to appreciate.
</item 196>

<item 197>
'They seemed primed to take over': How the Great Dying doomed the 'beast tooth' and set the stage for the dawn of the dinosaurs (Live Science: The Most
Interesting Articles, 2023-10-01T08:00:25+00:00)
Dinosaurs, it turns out, were direct beneficiaries of the P-T extinction event.

Midway through the Paleozoic, around 420 million years ago, we saw the emergence of plants with roots, stems, and leaves, which as we now know helped accelerate
chemical weathering by producing acids that dissolve rock, helping cycle water from the soil back into the atmosphere. This may have led to a slow, steady
decrease in atmospheric CO2 levels through the late Paleozoic. The spread of these vascular plants, however, also led to a new source of organic matter that
could be buried on land or carried off in rivers for ocean burial. Increased burial of organic matter causes rising atmospheric oxygen levels because that
organic matter is the product of photosynthesis, which splits up oxygen and carbon atoms. The carbon, once buried, is no longer available to cannibalize the
liberated oxygen.
</item 197>

<item 198>
Patterns of Surface Warming Matter for Climate Sensitivity (Eos: Earth And Space Science News, 2023-10-31T12:03:09+00:00)
For example, the cooling pattern during the Last Glacial Maximum (LGM) differed from the warming pattern observed currently and from those expected for the next
couple of decades and expected in the equilibrium following a doubling of carbon dioxide, not only in sign but also in the spatial distribution of magnitudes.
The LGM currently provides the best constraint on the upper bound of equilibrium climate sensitivity [Sherwood et al., 2020], and hence, the details of the
pattern effect matter greatly.

Outstanding questions concern how representative pattern changes in the past century, the past millennium, or quasi-equilibrated times millions of years ago are
of expected future changes.
</item 198>

<item 199>
Patterns of Surface Warming Matter for Climate Sensitivity (Eos: Earth And Space Science News, 2023-10-31T12:03:09+00:00)
Acknowledgments

The authors thank all participants of the US CLIVAR pattern effect workshop. M.Z.’s work was supported by the U.S. Department of Energy (DOE) Regional and
Global Model Analysis program area and was performed under the auspices of DOE by Lawrence Livermore National Laboratory under contract DE-AC52-07NA27344. P.C.
was supported by the UK Natural Environment Research Council, grants NE/T006250/1 and NE/V012045/1. T.A. was supported by the Met Office Hadley Centre Climate
Programme funded by the Department of Business, Energy and Industrial Strategy and received funding from the European Union’s Horizon 2020 research and
innovation program under grant agreement 820829. M.R. was supported by NASA under grant 80NSSC21K1042.

References

Andrews, T., et al. (2022), On the effect of historical SST patterns on radiative feedback, J. Geophys. Res.
</item 199>

<item 200>
New ultrathin materials can pull climate-warming CO2 from the air (Science News For Students, 2023-12-15T11:30:00+00:00)
Several research groups have been exploring MXenes’ potential to capture CO 2 from the air. In the Linköping experiments, “CO 2 stuck to the MXene surface like
refrigerator magnets,” Persson says. “It was absolutely amazing.” His group has shown that MXenes can sponge up as much as half their weight in CO 2 .

One large family

MXenes don’t exist in nature. Scientists have to make them.

This is freshly produced MXene, which normally forms a dark powder when dry. This MXene contains alternating layers of vanadium (M) and carbon (X) atoms.
Karamullah Eisawi/Tulane Univ.

They do this using other labmade compounds called MAX phases. Like MXenes, MAX phases are layered crystals. But MAX phases have extra sheets of metal “A” that
sandwich between their M and X layers.

To turn MAX phases into MXenes, scientists must eat away the A layers using a strong acid.
</item 200>
=== END ITEM id=352c6b506302eb67 ===
