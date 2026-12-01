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

=== ITEM id=b99df7bdbc3041e1 ===
Gold sentences and facts:
Sentence 0: “The product 6PPD-quinone, which was identified in late 2020, requires more research to understand what impact, if any, it may have on aquatic life or the environment,” Goodyear SVP of global operations and CTO Chris Helsel says.
  Fact 0.0: 6PPD-quinone was identified in late 2020
  Fact 0.1: 6PPD-quinone requires more research to understand what impact, if any, it may have on aquatic life or the environment
  Fact 0.2: Chris Helsel is Goodyear's SVP of global operations and CTO
  Fact 0.3: Chris Helsel says the 6PPD-quinone statement
Sentence 1: In our report, a former VP at an industrial automation vendor shared, “Digital solutions provide the visibility, analysis, and insight needed to address the challenges inherent in sustainability goals.
  Fact 1.0: The report contains a quote from a former VP at an industrial automation vendor
  Fact 1.1: The former VP at an industrial automation vendor said digital solutions provide visibility, analysis, and insight
  Fact 1.2: The digital solutions address the challenges inherent in sustainability goals

Retrieved items:
<item 1>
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
</item 1>

<item 2>
A provocative role for technologists in product innovation (TechCrunch, 2023-12-21T16:35:31+00:00)
Technologists must “find the grain” of a technology. In this way, they become an intermediary between the abstract nature of design and the pedantic nature of
technology. This philosophical perspective is especially important when a product is in a growth stage or when using emerging technologies.

Regardless of whether your product is growing or in a stable stage or employs established or emerging technologies, integrating technologists into the product
strategy and design process enriches the final outcome. There is a technology perspective extending beyond the operations and mechanics of the code “factory
floor,” which provokes innovation. Sometimes this leads to small, impactful moments of innovation — and sometimes it is a brilliant revolution.
</item 2>

<item 3>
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
</item 3>

<item 4>
Fundamental Investing: The Art of Relative Valuation (Business Line, 2023-10-14T15:38:28+00:00)
When the risks are higher, you must apply a higher margin of safety before choosing the stock.

Another thing to bear in mind when it comes to EV-based valuation — any change in EV will impact only the equity value. For example, if EV of a company is ₹100
and it has ₹50 in debt, then the value of its equity is ₹50. In this case, if you think EV can increase by 10 per cent, the value of equity will increase by 20
per cent, and the reverse is also true. The higher the leverage, more the impact of change in EV on the value of the stock (both ways).

Keep a weather eye on Ketchup Economics

Given the fact that relative valuation is based on comparison with peer multiples, investors must take measures to check whether the peer multiples are
reasonable as well. An overvalued peer cannot be used to justify expensive valuation in one stock. This is what economist Larry Summers termed as Ketchup
economists/economics.
</item 4>

<item 5>
2023 in social media: the case for the fediverse (The Verge, 2023-12-19T13:00:00+00:00)
Forget the hand-wavy protocol stuff for a second — one of the best things about embracing ActivityPub is that it sticks a crowbar into a single Voltron-ic
product like Facebook or Twitter or Snapchat and pries it apart into its component pieces, each one ripe for innovation and new ideas.

We’re still in the very early days of the fediverse, and it’s going to be messy for a while. It might feel like you’re seeing the same posts too many times, and
like you see some posts that obviously weren’t meant to be seen in the app or feed you’re using. Some particularly thirsty influencers are going to go hard on
cross-posting tools that threaten to clutter up all your feeds everywhere and become totally unavoidable. This is not a problem with the protocols; it’s an
opportunity for better products. There’s plenty of money to be made in the fediverse, and plenty of space for new products to take off.
</item 5>

<item 6>
Tires are saving us — and killing us, too (The Verge, 2023-11-17T13:45:00+00:00)
It relies on modern composites instead of air pressure to provide the right mix of stiffness and flex with significantly more durability. Michelin says it could
reduce tire replacements by 20 percent. Variations of this theme have been in development for decades, but models are in testing now for consumer and industrial
use.

Goodyear gave us a more radical vision of a more distant future tire with 2020’s ReCharge concept, which proposed that a biodegradable tread could be recharged
simply by inserting refillable capsules with seasonal compounds. As a concept, it’s pretty far out there. Goodyear’s Helsel confesses as much, calling them
“purely conceptual designs” that “might never be produced as such.” However, he says that the non-pneumatic nature of those concepts, and the advanced sensors
embedded within, are indicative of ongoing research into future tires.

Another concept, though, is less about increasing the sustainability of tires and more about increasing the viability of EVs.
</item 6>

<item 7>
Here’s how Rainforest, a budding Stripe rival, aims to win over software companies (TechCrunch, 2023-10-08T14:16:01+00:00)
They said: “Visa and MasterCard once imposed similar anti-steering rules on merchants accepting their cards but, after the Justice Department sued the networks
for antitrust violations, they agreed in 2010 to eliminate their anti-steering rules as part of the settlement. With payments transitioning into the digital
realm, PayPal has simply ripped a page right from the Visa and MasterCard [sic] playbook.”

Meanwhile, Patrick McGahan, a partner at Scott+Scott who focuses on antitrust litigation, had an interesting take that actually involves both of those card
giants. He told TechCrunch that the case illustrates that “the tensions between merchants and the payment system providers are not over, and that litigation
regarding this key cost faced by merchants is likely to continue for some time.”

He added: “Platform companies that operate as gatekeepers in their market, such as PayPal, will continue to be the subject of antitrust litigation as a result
of the significant fees they charge.
</item 7>

<item 8>
Consistent policy is key to unlocking the climate tech boom, but the UK’s U-turn isn’t helping (TechCrunch, 2023-10-13T17:00:20+00:00)
When British prime minister Rishi Sunak appeared in front of the hastily assembled press on September 20, the letter-crammed slogan on his lectern caused the
country to squint: “Long-term decisions for a brighter future,” it read.

We now know, of course, there was little in the speech that followed that brought hope. Certainly not concerning the technological fight for our future climate.

Not that long ago, the UK seemed a rather brighter beacon in the industrial transition toward reversing the global climate breakdown. The countrywide goals were
laid out. COP26 at least offered a forum and a spotlight. London has made strides in establishing itself as a hub for green tech startups. On the narrow but
viable path toward net zero, leaders were at least taking the right steps.

Then came the nadir of the last few weeks.
</item 8>

<item 9>
The people who ruined the internet (The Verge, 2023-11-01T13:00:00+00:00)
“I would wake up in a city and not know what time zone I was in,” he recalled. To slow the pace, he upped it to $5,000 a day, but “it seemed the more I raised
my rates, the more gigs I was getting.”

Nowadays, he mostly invests in cannabis and psychedelics. SEO just got to be too complicated for not enough money, he told me. Ward had told me the same thing,
that she had stopped focusing on SEO years ago.

I was considering how it was possible that so many people have been complaining recently about SEO ruining the internet if these people were telling me the SEO
business is in decline when I met Jairo Bastilla. He was the kind of tall, charming man who described himself multiple times as “a nerd,” and he pointed out
that even though working directly with search engine rankings is “no longer monetizing at the highest payout,” the same “core knowledge of SEO” remains relevant
for everything from native advertising to social media.

Translation? SEO is now baked into everything.
</item 9>

<item 10>
Amazon’s iRobot purchase sucks up formal competition concerns in EU (TechCrunch, 2023-11-27T23:29:10+00:00)
The EU has reached this pass of laying out formal concerns after conducting what it describes as a “wide-ranging investigation to understand the market and the
potential impact of the deal”, which it says included analysing internal documents provided by Amazon and iRobot and gathering views from market participants
such as suppliers of RVCs and other smart home devices, as well as from providers of online sales channels.

It also says it closely cooperated with other competition authorities during both the initial investigation and the in-depth investigation, adding that it will
continue to do so during the remainder of the in-depth investigation. Although the U.K.’s competition authority already cleared the deal back in June.

Amazon was contacted for a response to the EU’s statement of objections. A company spokesperson sent us this statement in which it claims iRobot faces “intense
competition” from other RVC suppliers:

We continue to work through the process with the European Commission and are focused on addressing its questions and any identified concerns at this stage.
</item 10>

<item 11>
Discogs’ vibrant vinyl community is shattering (The Verge, 2023-10-07T14:00:00+00:00)
According to the sellers who spoke with The Verge, bugs abound: the European seller, for example, had just been dealing with an issue with the platform’s refund
button. “Discogs said it was PayPal’s fault, and PayPal said it was Discogs’ fault,” he says. “It caused stress for the buyers, and so I had to do direct
refunds — which meant I was refunding not just what I made but Discogs’ and PayPal’s commissions as well, effectively losing money on the refund.” Melkisethian,
speaking a month later, had just noticed a shift in the way shipments are processed that required manually entering information in steps that used to be
automated.

Besides the baseline functionality of the site, there are other improvements that could bring Discogs closer in line with its competitors. “There are other
seller tools and seller initiatives that we’ve been asking for for years that have never been done — like any kind of tie-in with Google, any kind of
integration with social media, the kinds of things basically other platform has,” says Martin.
</item 11>

<item 12>
The people who ruined the internet (The Verge, 2023-11-01T13:00:00+00:00)
Because they haven’t, he insisted. If anything, search results have gotten a lot better over time. Anyone who thought search quality was worse needed to take a
hard look in the mirror.

“We have an entire generation that grew up expecting the search box to do the work for them,” he said. “We might do a better job of matching for a bulk of
people, but for people who are super sensitive, when they have that fail moment, now it becomes, ‘All my searches aren’t good.’”

The problem was not Google. The problem was not SEOs. The problem was kids these days.

Of course Sullivan would say this, though. He works for Google. I felt like I began to understand why many SEOs had told me that Cutts’ departure had marked a
major turning point in the history of the internet, emblematic of Google’s transition from idealistic startup to one of the most valuable and powerful companies
to ever exist.
</item 12>

<item 13>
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
</item 13>

<item 14>
When it comes to generative AI in the enterprise, CIOs are taking it slow (TechCrunch, 2023-12-15T18:45:09+00:00)
Sharon Mandell, CIO at Juniper Networks, says that her company is participating in an initial pilot with Microsoft around Copilot for Office 365, and
anecdotally, she has heard a range of feedback from people who love it to those who are less impressed, but she says trying to measure increased productivity
remains a challenge, even with Microsoft beginning to provide dashboards that at least show the level of adoption and usage.

“The hard thing about this is you don’t have data on people’s level of productivity. So no matter what, you’re using somewhat anecdotal information until you
get really good at understanding these dashboards from Microsoft showing you how people are using it,” she said.
</item 14>

<item 15>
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
</item 15>

<item 16>
The Steam Deck OLED improves much more than its screen (Polygon, 2023-11-09T18:00:00+00:00)
The panel has a wider color gamut (110% DCI-P3, for the visual obsessives) and the beautiful, inky blacks that OLED dorks like myself adore.

Steam Deck OLED’s bigger, better battery Valve’s promise of 30-50% more battery raised one obvious question: Is that comparing the OLED model with a Steam Deck
running its original firmware (which had poor battery life), or a Steam Deck using the latest firmware? Valve’s answer: the latter! So if you’re a Steam Deck
owner, expect those big battery improvements over your current Steam Deck experience.

The OLED panel also has a 90 Hz refresh rate — perfect for frame doubling from 45 frames per second. In case that jargon means nothing to you, suffice it to say
that gameplay on the Steam Deck OLED looks smoother.
</item 16>

<item 17>
Here’s how Rainforest, a budding Stripe rival, aims to win over software companies (TechCrunch, 2023-10-08T14:16:01+00:00)
“We look forward to focusing on the momentum for the business and how we can help the retailers, especially the big retailers who are looking to us to innovate
for them, because this is a tough year for retailers.”

You might remember that Bolt, which provides checkout technology to merchants, and its co-founder Ryan Breslow, were subpoenaed last year by the SEC to
investigate whether the company violated any securities laws during fundraising in 2021 when Bolt was seeking its $355 million Series E round that valued the
company at $11 billion.

The investigation took about 15 months, but news of that probe didn’t go public until July of 2023. Shortly thereafter on August 23, the SEC said, in a letter
viewed by TechCrunch, it was not recommending an enforcement action for the company.

Kuruvilla spoke with me about how, exactly, the company can put something like this behind it, what it told customers and what’s next. Read more.
</item 17>

<item 18>
Bringing aqueous rechargeable zinc iodine batteries to the mainstream energy market (Advanced Science News, 2023-09-26T11:50:40+00:00)
This has the effect of mitigating the diffusion back and forth of polysulfide between anode and cathode, the so-called “shuttle effect”, which can cause poor
cycling stability and severe anode corrosion in batteries. The use of a hydrogel electrolyte also has the effect of accelerating the iodine conversion reaction
on the cathode side.

Fan explained that the anode and cathode of the hydrogel have different functional groups that make it both zincophilic (with an affinity for zinc ) and
iodophilic ( with an affinity for iodine), respectively.

On the anode side of the battery, this has the effect of repelling dissolved polyiodides — negatively charged ions composed entirely of iodine atoms — allowing
the zinc to be deposited uniformly, protecting the anode from iodine-caused corrosion.
</item 18>

<item 19>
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
</item 19>

<item 20>
Digital twin market: Analyzing growth and 4 emerging trends (Iot Business News, 2023-11-18T16:01:30+00:00)
A digital twin strategy as part of an overall digitalization plan can be a crucial capability for asset-intensive industries and needs to encompass the entire
asset lifecycle, process, and value chain from design and operations through maintenance and strategic business planning.”

Example: Aden, a Chinese integrated facility service provider, created a digital twin for one of its commercial centers in Chengdu, China. The digital twin was
designed to help facility managers inspect, maintain, and repair building assets. 3D simulations assist facility managers in visualizing, predicting, and
optimizing energy consumption, and the expected benefits include lower annual energy consumption, water usage, and waste.

Trend 2: Digital twins employed as virtual sensors in complex conditions

Virtual sensors approximate data that otherwise cannot be obtained via physical sensors, often due to physical sensors being impractical, costly, or hazardous
to employ. Companies are now building digital twins to model hardware and calculate data based on other conditions. This not only allows the collection of data
from complex equipment but also enables operators to track equipment performance and predict maintenance and downtimes.
</item 20>

<item 21>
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
</item 21>

<item 22>
Strategizing for sustainable development (Business World, 2023-11-05T11:26:10+00:00)
Public policies attempt to fulfill one or more of the following objectives: efficiency, equity, and stability. Efficiency and stability are necessary conditions
for sustainable growth while equity helps make development inclusive.

This is the second article in our series following the 2nd SGV Tax Symposium, which focused on how a sustainable and effective tax ecosystem can advance the
sustainability agenda for both the public and private sectors.

In this article, we will discuss the Philippine strategy for sustainable development.

GROWTH THROUGH TRADE AND INVESTMENT

The Philippine Development Plan (PDP) 2023-2028 aims for a deep economic and social transformation to reinvigorate job creation and accelerate poverty reduction
by steering the economy back to a high-growth path. In this regard, two main performance indicators are identified and will be monitored by the National
Government.

The first is for the country to graduate into upper middle-income class status within the term of the current administration.
</item 22>

<item 23>
The people who ruined the internet (The Verge, 2023-11-01T13:00:00+00:00)
Forrester has a holistic understanding of the delicate push and pull between the SEOs desperate for clues on how to do their jobs better and the search engine
trying to keep its secret-sauce algorithm proprietary. He also knows a huge range of people in the industry. Like Schwartz, he wanted to emphasize how hard
everyone works. “I’ve lost track of how many people I know who built companies and sold them and have just, like, made wealth,” he told me. “That is not a
40-hour commitment in the week. That is a 400-hour commitment.” (For the record, there are 168 hours in a week.)

These days, Forrester lives in Los Angeles, and he asked me to meet him at one of his favorite restaurants, which felt like a British pub operated by Disney
World, tucked away in a desert strip mall. Inside, every inch was covered in Anglophile paraphernalia, including Union Jack flags, a mural of Big Ben, and a red
phone booth.
</item 23>

<item 24>
The people who ruined the internet (The Verge, 2023-11-01T13:00:00+00:00)
Some people consider EEAT part of what’s making results better than ever. Others see it as a form of censorship, disproportionately affecting right-wing
perspectives. Not every search query takes EEAT into account; Google has described heightened concern over sites that could impact safety, happiness, and the
ability to be an informed citizen. But the point that really hit me was that for certain kinds of information, Google had undone one of the fundamental elements
of what had made its results so appealing from the start. Now, instead of wild-west crowdsourcing, search was often reinforcing institutional authority.

You can’t just be the most powerful observer in the world for two decades and not deeply warp what you are looking at

This felt complicated at best. When it comes to health and wellness, for example, quackery is often in the eye of the beholder. Everyone knows someone who has
struggled with the limits of Western medicine. So much of the original draw of the internet was the opportunity for outlier voices to be heard alongside
established experts and elites.
</item 24>

<item 25>
Digital twin market: Analyzing growth and 4 emerging trends (Iot Business News, 2023-11-18T16:01:30+00:00)
In terms of the digital twin market, our market model only considers software spending for digital twins, which we break into two scopes:

Broad digital twin market – includes the revenue for all software solutions that provide capabilities that are used for digital twins, such as solutions that
integrate data sources into a digital twin and are capable of simulation, visualization, and predictions

– includes the revenue for all software solutions that provide capabilities that are used for digital twins, such as solutions that integrate data sources into
a digital twin and are capable of simulation, visualization, and predictions Narrow digital twin market – only considers spending for digital twin-specific
software, such as software intended to model the digital twin data

Though hardware and services related to digital twins can bolster the capabilities of digital twin software, we only view them as supporting services for the
software, and we do not consider them in our digital twin market model. That said, this ability to bolster capabilities means they can aid digital twin market
growth, as shown in some of the trends below.
</item 25>

<item 26>
Strategizing for sustainable development (Business World, 2023-11-05T11:26:10+00:00)
For the energy sector in particular, amendments to the PSA are envisioned to help raise the capital needed to speed up the energy transition of the country to
renewables.

In addition, the Regional Comprehensive Economic Partnership (RCEP), a trading bloc that encompasses the ten members of the Association of Southeast Asian
Nations (ASEAN) and the ASEAN Plus One Free Trade Agreement (FTA) partners Japan, China, South Korea, Australia, and New Zealand, is already in force for the
Philippines, helping ease market access through trade and investment rules and supporting global and regional supply chains. The Philippines can potentially
position itself as a regional manufacturing hub if the right incentives and policy measures are put in place to encourage local and foreign investors to
participate. Together, trade and investment are expected to play an important role in attaining economic transformation, the second goal of the PDP.

HUMAN CAPITAL AND INFRASTRUCTURE

The ability of people to take advantage of market opportunities arising from investment rests on human capital.
</item 26>

<item 27>
Digital twin market: Analyzing growth and 4 emerging trends (Iot Business News, 2023-11-18T16:01:30+00:00)
Based on these observations and additional insights from our report, our current projection estimates that the global digital twin market could grow at a CAGR
of approximately 30% between 2023 and 2027.

Against the backdrop of this growing market, the report notes eight trends that help promote the advancement and adoption of digital twins. Here, we will focus
on four:

1. Digital twins deployed to meet sustainability goals

2. Digital twins employed as virtual sensors in complex conditions

3. Partnerships between cloud hyperscalers and OT and simulation specialists

4. Initiatives promoting interoperability of digital twins across multifaceted systems

Before we dive into these trends, and to provide context, it is helpful to understand how IoT Analytics defines digital twins and the digital twin market.

Defining digital twins and the digital twin market

In our March 2023 Decoding Digital Twins article, we define digital twins as a virtual model replicating the behavior of an existing or a potential real-world
asset, system, or multiple systems.
</item 27>

<item 28>
Sam Altman backs teens’ startup, Google unveils the Pixel 8 and TikTok tests an ad-free tier (TechCrunch, 2023-10-07T20:15:26+00:00)
Battery-boosting software tech: Tim covers Breathe Battery Technologies, a startup that’s developed a bit of software that can be slipped into just about any
lithium-ion battery in use today — endowing it with either faster charging speeds or greater longevity.

What lies beyond ChatGPT: Anna surveyed 10 investors about the future of AI and what they believe might be the next big thing. Among other topics, they touched
on where startups still stand a chance, where oligopoly dynamics and first-mover advantages are shaping up and the value of proprietary data.
</item 28>

<item 29>
Fundamental Investing: The Art of Relative Valuation (Business Line, 2023-10-14T15:38:28+00:00)
And it’s totally fine to be an investor relying on relative valuation to make your savings work for you, provided you approach it the right way and ensure
adequate risk management. In relative valuation, the broader you assess the valuation, ie assess valuation multiple against more parameters, the better the
perspective you get.

In simple words, one way to understand the difference between absolute valuation (explained in last week’s edition) and relative valuation is this – absolute
valuation is made up of an interesting story that is backed by credible and validated numbers, while relative valuation is made up of an interesting number
backed by a credible and validated story.

What are those numbers in relative valuation? Every number in relative valuation is the result of a number A divided by a number B. For example, PE is price of
the stock divided by its earnings. These are all numbers that are used to compare against similar metrics of other stocks and assess the merits of the stock.

Before we proceed on using relative valuation to pick stocks, it is important to understand that you can do relative valuation using equity multiples or
firm/enterprise multiples.
</item 29>

<item 30>
Tesla ‘digs its own grave with the Cybertruck,’ Convoy collapses and Rivian scores a win at Rebelle (TechCrunch, 2023-10-22T19:15:29+00:00)
California-based EV startup Pebble unveiled a prototype of its flagship all-electric travel trailer. The $100,000 EV is designed to support a digital nomad
looking to get lost in the wilderness — it can live off-grid for seven days.

Commercial EV startup REE Automotive has reported an order book that now totals $25 million for its modular battery EV platforms, dedicated to B2B customers.

About 10,000 of Rivian’s all-electric vans are delivering packages throughout the U.S. for Amazon.

Tesla has urged the Biden administration to adopt stricter fuel economy standards than the NHTSA has proposed. Most other automakers have already said the
NHTSA’s proposal was unfeasible, so Tesla’s call on regulators to double down seems to be yet another way the EV maker can one-up its competitors.

Toyota has also joined the NACS bandwagon. The automaker will build certain Toyota and Lexus vehicles from 2025 onward with an NACS port.
</item 30>

<item 31>
The Apple Watch’s double tap gesture points at a new way to use wearables (The Verge, 2023-10-25T17:04:01+00:00)
To my surprise, it feels less gimmicky than I expected. But despite Apple’s efforts, it doesn’t take long to run into double tap’s limitations.

Double tap makes using the Smart Stack more intuitive, but I wish it could scroll AND select. GIF by Amelia Holowaty Krales / The Verge

Media controls are a good example. Should a double tap either pause or play your music? Or should it let you skip to the next track? If you’re someone who uses
your smartwatch to control playback on smart speakers, the former makes more sense. If you’re a runner and the wrong song pops up on your playlist, the latter
is more useful. I’ve run into this in various scenarios, but this happens to be one of only two instances where you can choose what double tap does. (For me,
I’ve set double tap to skip to the next track.)

That lack of choice is also apparent in third-party apps.
</item 31>

<item 32>
The people who ruined the internet (The Verge, 2023-11-01T13:00:00+00:00)
My harshest assessment of the 200 digital marketers taking shots and swaying to a dancehall reggae band was that they dressed like they lived in Florida, which
almost all of them did.

Take Missy Ward, a blonde in an orange bandage dress so tight she told me she couldn’t take full steps. She laughed as she explained that she’d ordered the
dress on Amazon and hadn’t tried it on until the day of the alligator party. Ward had a feisty, wry energy that made me want to root for her. When she started
doing SEO in 1998, she said, it was “five girls and all dudes.” She eventually sold her company for $40 million. Somehow, in the moment, I was psyched to hear
this. She was being so patient, explaining the history of SEO and suggesting other people for me to reach out to. I should really go talk with that guy across
the room, who had a long-running podcast about SEO, she said, the one in the sky blue polo.
</item 32>

<item 33>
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
</item 33>

<item 34>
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
</item 34>

<item 35>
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
</item 35>

<item 36>
Hitting the Books: We are the frogs in the boiling pot, it's time we started governing like it. (Engadget, 2023-10-01T14:30:34+00:00)
Authoritarians know this, and this is why they have troll farms that can manipulate the range of solutions and the sentiments about them.

The Internet as we experience it represents a central obstacle to climate action, through several mechanisms. Promotion of false information about climate
change is only one of them. There’s general political polarization, which inhibits the coalitions we need to build to realize clean energy, as well as creates
paralyzing infighting within the climate movement about strategies, which the platforms benefit from. There’s networked opposition to the infrastructure we need
for the energy transition. There’s the constant distraction from the climate crisis, in the form of the churning scandals of the day, in an attention economy
where all topics compete for mental energy. And there’s the drain of time and attention spent on these platforms rather than in real-world actions.

Any of these areas are worth spending time on, but this essay focuses on how the contemporary media ecology interferes with climate strategy and infrastructure
in particular.
</item 36>

<item 37>
When it comes to generative AI in the enterprise, CIOs are taking it slow (TechCrunch, 2023-12-15T18:45:09+00:00)
A July Morgan Stanley survey of large company CIOs found that many were proceeding cautiously, with 56% of respondents reporting that generative AI was having
an impact on their investment priorities, but only 4% had actually launched significant projects. In fact, most were still in the evaluation or proof of concept
phase. This may be a fast moving area, but it fits with what we’re hearing in conversations with CIOs as well.

That said, much like the consumerization of IT a decade ago, CIOs are under pressure to deliver the kind of experiences people are seeing when they play with
ChatGPT online, says Jon Turow, a partner at Madrona Ventures.

“I think it’s undeniable that enterprise employees, who are the internal customers of the CIO or CTO, have all tried ChatGPT and they know what amazing looks
like. They know where it’s early, and they know where it’s inspiring, and for lack of a better word, where they see greatness.
</item 37>

<item 38>
Hitting the Books: We are the frogs in the boiling pot, it's time we started governing like it. (Engadget, 2023-10-01T14:30:34+00:00)
Scholars have argued that putting too much emphasis on the platforms can be too simplistic and reeks of technological determinism; they have also pointed out
that cultures like the United States’ and the legacy media have a long history with post-truth. That said, there are certainly dynamics going on that we did not
anticipate, and we don’t seem quite sure what to do with them, even with multiple areas of scholarship in communication, disinformation, and social media and
democracy working on these inquiries for years.

What seems clear is that the Internet is not the connectedness we imagined. The ecology and spirituality of the 1960s, which shaped and structured much of what
we see as energy democracy and the good future today, told us we were all connected. Globally networked — it sounds familiar, like a fevered dream from the
1980s or 1990s, a dream that in turn had its roots in the 1960s and before.
</item 38>

<item 39>
Robotics Q&A with Boston Dynamics’ Aaron Saunders (TechCrunch, 2023-12-09T16:05:51+00:00)
When would you pay as much for a robot as you would a car? When it achieves the same level of dependability and value you have come to take for granted in the
amazing machines we use to transport us around the world.

What important robotics story/trend isn’t getting enough coverage?

There is a lot of enthusiasm around AI and its potential to change all industries, including robotics. Although it has a clear role and may unlock domains that
have been relatively static for decades, there is a lot more to a good robotic product than 1’s and 0’s. For AI to achieve the physical embodiment we need to
interact with the world around us, we need to track progress in key technologies like computers, perception sensors, power sources and all the other bits that
make up a full robotic system. The recent pivot in automotive towards electrification and Advanced Driver Assistance Systems (ADAS) is quickly transforming a
massive supply chain. Progress in graphics cards, computers and increasingly sophisticated AI-enabled consumer electronics continues to drive value into
adjacent supply chains.
</item 39>

<item 40>
A tale of two research institutes (TechCrunch, 2023-10-01T13:51:56+00:00)
Certainly most of the R&D budget inside of Toyota is spent figuring out how to make the next car or maybe the car five years from now. But there’s this notion —
and I’m sure Hyundai shares this — that we’re at the once-in-a-century time for transformation in the car industry. Battery electric vehicles are much simpler
to make than cars have been in the past — no engine, no transmission, etc. So, we’re going to have to compete in a much fiercer way in cars. But also, can we
use the skills, the dreams and the hopes of the company to go beyond cars? TRI’s job is to actually think about [what’s] next. What’s next after cars, as well
as some fancy stuff on cars.”

For TRI, much of the “what’s next” focuses on supporting aging populations. The organization invests a good portion of its resources to building out technology
designed to help older people live more independently. That’s at the root of the research we shared from the institute last week.
</item 40>

<item 41>
New ultrathin materials can pull climate-warming CO2 from the air (Science News For Students, 2023-12-15T11:30:00+00:00)
So water and oxygen make MXenes less reactive. But scientists think they can overcome this problem by tweaking MXenes’ structure. Capping the materials’ edges
with bulky salts, for instance, could shield MXenes from damage by oxygen.

It’s also hard, right now, to make large amounts of MXenes. In the lab, researchers can make only several kilograms (pounds) in a single batch. Several
companies are working out how to boost batch sizes.

But Thakur points out one irony: Making MXenes for carbon capture can have a big carbon footprint. It takes a lot of electricity to get the heat needed to make
them, she notes. Much of that electricity is made using CO 2 -spewing fossil fuels. It’s important to make sure that the energy used to make these materials
doesn’t spew more CO 2 than the MXenes can later sop up. Otherwise, that would defeat their use in carbon capture.
</item 41>

<item 42>
Nobel Prize winner shocked by early morning phone call from Sweden: 'It was ringing during the night, but I didn’t answer it because I’m trying to get some
sleep, basically' (Fortune, 2023-10-04T21:15:43+00:00)
Rigoberto Advincula, a materials chemist at Oak Ridge National Laboratory in Tennessee, said the work helped bridge the fields of physics and chemistry, adding:
“This technology is very easy to reproduce — that’s why it became so popular and so widespread.”

Today quantum dots are commonly used in electronics displays and biomedical imaging. The florescent quality of the particles allows researchers to track how
drugs are delivered within the human body, as well as to study the precise location and growth of a tumor, for example.WERE THE WINNERS ANNOUNCED PREMATURELY?

Swedish media reported hours before Wednesday’s announcement that the Royal Swedish Academy of Sciences had sent out a news release that identified Bawendi,
Brus and Ekimov as the latest Nobel laureates.

Public broadcaster SVT said the release said they were receiving the prize for the “discovery and synthesis of quantum dots.”
</item 42>

<item 43>
New ultrathin materials can pull climate-warming CO2 from the air (Science News For Students, 2023-12-15T11:30:00+00:00)
These materials are harder to make than MXenes. So most research on them has been done with math or computer models. But MBenes could have unique mechanical and
electrical traits, Ozkan’s team finds. And those just might help them last through many, many cycles of CO 2 capture and release.

Each year, human activities spew tens of billions of tons of CO 2 into the air. That’s equivalent to the weight of tens of billions of elephants. Carbon
absorbers, including MXenes or MBenes, can’t catch it all. As such, they’re never going to replace the need for reducing emissions of CO 2 and other greenhouse
gases.

Still, given the urgency of climate change, even a quick or partial fix — such as carbon capture — can’t be ignored. “At this point in time,” says Persson, “we
need to look at all the possible solutions.” And MXene-like materials are emerging as potentially important candidates.
</item 43>

<item 44>
Hitting the Books: We are the frogs in the boiling pot, it's time we started governing like it. (Engadget, 2023-10-01T14:30:34+00:00)
What comes to mind? If you recombine the familiar characters from these stories, perhaps it looks like climate activists using the capabilities of the Internet
to further both networked protest and energy democracy. In particular, advocacy for a version of “energy democracy” that looks like wind, water, and solar;
decentralized systems; and local community control of energy.

In this essay, I would like to suggest that this is not actually where the three forces of rising authoritarianism x climate change x tech platforms domination
leads. Rather, the political economy of online media has boxed us into a social landscape wherein both the political consensus and the infrastructure we need
for the energy transition is impossible to build. The current configuration of the Internet is a key obstacle to climate action.

The possibilities of climate action exist within a media ecosystem that has monetized our attention and that profits from our hate and division. Algorithms that
reap advertising profits from maximizing time-on-site have figured out that what keeps us clicking is anger.
</item 44>

<item 45>
Earnings week ahead: DocuSign, NIO, Broadcom, GameStop and more (Seeking Alpha, 2023-12-03T13:02:00+00:00)
Also reporting: ChargePoint Holdings (CHPT), C3.ai (AI), Veeva Systems (VEEV), Chewy (CHWY), Campbell Soup Company (CPB), Toll Brothers (TOL), Brown-Forman
Corporation (BF.B), Powell Industries (POWL), United Natural Foods (UNFI), Ollie's Bargain Outlet Holdings (OLLI), Semtech Corporation (SMTC), Braze (BRZE),
Verint Systems (VRNT), Sprinklr (CXM), Argan (AGX), Sportsman's Warehouse Holdings (SPWH), Korn Ferry (KFY), John Wiley & Sons (WLY), Amtech Systems (ASYS),
Couchbase (BASE), Vera Bradley (VRA), Barnes & Noble Education (BNED), Oxford Industries (OXM), and more.

Thursday, December 7

DocuSign (DOCU)

Online signature company DocuSign (DOCU) is scheduled to release its Q3 results on Thursday following the closing bell.
</item 45>

<item 46>
Nobel Prize winner shocked by early morning phone call from Sweden: 'It was ringing during the night, but I didn’t answer it because I’m trying to get some
sleep, basically' (Fortune, 2023-10-04T21:15:43+00:00)
Quantum dots are tiny inorganic particles that glow a range of colors from red to blue when exposed to light. The color they emit depends upon the size of the
particle.

Scientists can engineer the dots from materials that include gold to graphene to cadmium, and create their color by controlling their size. The tiniest
particles, in which electrons are most tightly confined, emit blue light. Slightly larger particles, in which electrons bounce around a longer wavelength, emit
red light.

Chemists sometimes compare the size of the particle itself to a confining box.

The underlying “particle in a box” theory of quantum mechanics was first described nearly a century ago. But it wasn’t until several decades later that
scientists could manufacture quantum dots in a lab.
</item 46>

<item 47>
Meltwater, the media monitoring startup, gets a $65M investment from Verdane (TechCrunch, 2023-12-18T10:54:31+00:00)
The decline of print media digitized that effort, and then the rise of social media turned that into a wider game, sentiment analysis, and words became
structured, and more usually unstructured data. The influx of a whole new set of tools to glean insight out of that data turned a media challenge into a
technical one. Meltwater built AI in-house and has acquired a stream of businesses in an analytics consolidation play. (The most high-profile of these
acquisitions undoubtedly was DataSift, the groundbreaking firm that was an early friend of Twitter’s in monetizing its firehose only for that relationship to
turn sour.)

But now, it has a much bigger competitive threat: Companies like OpenAI and innovations in generative AI will change the game again in terms of search —
consumer and enterprise — and how any kind of business intelligence work gets carried out.
</item 47>

<item 48>
Digital twin market: Analyzing growth and 4 emerging trends (Iot Business News, 2023-11-18T16:01:30+00:00)
Example: In large motor applications, such as room-sized motors that pump high volumes of gas, oil, or other chemicals, operators need to monitor the motors’
temperatures—especially if the motors are high-powered and repeatedly started. If a motor is too hot during a restart, the components could cause serious
damage. Unfortunately, using a direct, physical sensor within a motor is often impractical, and operators must work from an assumptive time it takes for the
motor to cool (with an additional safety buffer time). This means motors can be down longer than necessary, impacting efficiency and revenue.

To address this issue, Siemens developed a prototype virtual sensor based on a digital twin. It offers a simulation of how a physical sensor would operate if it
were possible to install it within a motor. Using AR headsets, operators can see a simulation of the motor and its interior with a demonstrator superimposed
over it, and they can see the motor’s temperature.
</item 48>

<item 49>
Creation of quantum dots wins 2023 chemistry Nobel (Science News For Students, 2023-10-04T21:11:57+00:00)
“They’re the ones who built the foundation,” Chan says of the winners. “I’m really happy that the field is getting credit for really changing the world.”

Chan and his colleagues found one of the first uses for quantum dots in the 1990s. Their group used quantum dots to tag cells in lab experiments. But the Nobel
committee doesn’t just look at past impacts of a discovery, Chan notes. They also consider the effects a discovery may have in the future. And quantum dots
could have a whole medley of uses not yet explored. Chan’s team, for instance, is now using quantum dots to detect infections such as flu and HIV.

“I was absolutely thrilled to see this,” says Judith Giordan. She’s the president of the American Chemical Society. “We have three people recognized who brought
this technology from a dream, a hope, a theoretical construct … all the way through synthesis and manufacture.”
</item 49>

<item 50>
Cruise hits the brakes on driverless, UAW makes progress and more EV backpedaling (TechCrunch, 2023-10-30T10:15:24+00:00)
Petersen has spent the past month cutting costs, including laying off about 20% of its workers, or about 600 people.

If Flexport acquires the technology, the company plans to restore Convoy’s trucking services for as many customers and partners as possible, according to WSJ’s
source. And folks, that’s going to cost money. Is Petersen’s reign of financial frugality already over?

Other deals that got my attention …

Faction, the driverless tech developer, raised an undisclosed amount in a round led by TDK Ventures. Ducera Partners, Trucks Venture Capital and Fifty Years
also joined the round.

Ola Electric raised $384.4 million in a funding round, which included about $240 million in debt. Singapore’s sovereign wealth fund Temasek led the funding
round and Indian government-backed lender State Bank of India bankrolled the debt.
</item 50>

<item 51>
X (formerly Twitter) is worst for disinformation, per EU analysis (TechCrunch, 2023-09-26T13:02:43+00:00)
The law puts an obligation on so-called very large online platforms (VLOPs) to assess societal risks attached to their use of algorithms — and put in place
“reasonable, proportionate and effective mitigation measures” for identified risks, with their reporting and mitigation plans subject to independent audit and
oversight by the Commission.

We’ve reached out to the Commission with questions about how it plans to respond to this latest analysis of X’s role in spreading disinformation.

Update: A Commission spokesperson told us:

While the Code is voluntary, compliance with the DSA is not. The DSA is now legally binding on X/Twitter. This includes in particular the obligation of Very
Large Online Platforms, such as X/Twitter to mitigate the risks their platforms pose for the spread of disinformation. The TrustLab study to measure two
Structural Indicators covers signatories of the Code at the time of the launch of the exercise, which at the time included X/Twitter.
</item 51>

<item 52>
Tires are saving us — and killing us, too (The Verge, 2023-11-17T13:45:00+00:00)
That isn’t bad just for the salmon and the Pacific Northwest’s fishing industry. 6PPD-quinone is in us, too, and it only comes from tires. 6PPD helps tires
resist environmental damage, thus lasting longer between replacements. When 6PPD reacts with ozone, it becomes 6PPD-quinone.

“The product 6PPD-quinone, which was identified in late 2020, requires more research to understand what impact, if any, it may have on aquatic life or the
environment,” Goodyear SVP of global operations and CTO Chris Helsel says. That’s hardly a mea culpa, but the tire industry genuinely has been an active partner
in studying the problem.

Goodyear and other members of the US Tire Manufacturers Association actually encouraged 6PPD-targeting regulation enacted by the California Environmental
Protection Agency and have provided free tire compound samples to researchers.
</item 52>

<item 53>
A provocative role for technologists in product innovation (TechCrunch, 2023-12-21T16:35:31+00:00)
For most technical leads and software developers, this is a mode inversion from our traditional tactical and direct interaction with technology. The context
switch from daily build-and-operate is challenging but is paramount to developing successful and innovative products. We are uniquely positioned to generate
strategic insights translated from dense technical minutiae that drive innovative business cases and product experiences.

A technology innovation must solve a business problem, such as improving operational efficiency, growing existing revenue streams, or generating new ones. The
problem space may be customer-facing (e.g., how can we deliver a new feature?) or internal-facing (e.g., how can we make a process more efficient?). The problem
is the paramount concern. The specific technologies or innovations used to solve the problem are often less critical. We cannot lose perspective of the business
needs; otherwise, the activities become too academic or a paid hobby.

An ordinary domestic analogy is hanging a picture. The hole size, bracket, or tools used to hang the picture are immaterial as long as the picture is on the
wall and straight.
</item 53>

<item 54>
Consistent policy is key to unlocking the climate tech boom, but the UK’s U-turn isn’t helping (TechCrunch, 2023-10-13T17:00:20+00:00)
Then came the nadir of the last few weeks.

Last week, with the government’s already infamous U-turn on its green pledges, the nation joined in a consternated chorus with global leaders to lament the
prime minister’s short-sighted choice. Sunak has pushed back the British net-zero transition timeline by at least five years.

The first and most galling concern is, obviously, the consequences for the future of our species on this planet. The next biggest issue, currently being voiced
by leaders across industries and especially within the climate tech and climate finance sectors, is the message it sends out to those of us in the trenches
actually trying to build technology to change the world and enable a sustainable future.

That message is loud and clear: The U.K. government isn’t willing to be consistent when it comes to climate crisis response policy, which, aside from capital
and the support of nascent tech markets, is one of the most critical things anyone in our sector can hope for.
</item 54>

<item 55>
The Steam Deck OLED improves much more than its screen (Polygon, 2023-11-09T18:00:00+00:00)
Yes. But you might find that the screen and the battery justify the double dip. For someone like me, who puts hundreds of hours into the Steam Deck each year,
the upgrade is inescapable.

And if you don’t have a Steam Deck? How many times can I say it: This is my favorite console ever. And it just got better.

The Steam Deck OLED will be available Nov. 16 to purchase through the Steam storefront. The hardware was reviewed with a unit provided by Valve. Vox Media has
affiliate partnerships. These do not influence editorial content, though Vox Media may earn commissions for products purchased via affiliate links. You can find
additional information about Polygon’s ethics policy here .
</item 55>

<item 56>
Digital twin market: Analyzing growth and 4 emerging trends (Iot Business News, 2023-11-18T16:01:30+00:00)
Trend 3: Partnerships forged in the clouds: Hyperscalers team up with OT and simulation specialists

In the last few years, cloud hyperscalers like AWS and Microsoft Azure have introduced digital twin platforms, e.g., AWS IoT TwinMaker and Azure Digital Twins,
that allow for interconnecting various data sources and building digital twin topology. However, these companies realize they cannot deliver end-to-end digital
twin solutions by themselves and are thus partnering with OT and simulation companies to add capabilities to their networks.

Hyperscalers and OT companies

OT companies provide industrial data management capabilities and connections to millions of local physical assets. By partnering with hyperscalers, OT companies
can reach broader audiences looking for digital transformation solutions by offering typical cloud benefits like storage and computation power.

Example: In 2021, Siemens and AWS announced an expansion of their partnership, with digital twin technology being an area of focus.
</item 56>

<item 57>
A scientist reckons with climate grief (Yahoo News, 2023-12-24T13:06:02+00:00)
Months later, after returning “kicking and screaming” to the “quote-unquote real world,” Kalmus was planning a return trip to the Possibility Alliance over the
winter holidays.

He was still mulling why the Possibility Alliance’s “low energy” lifestyle had felt so meaningful and what was missing from modern life.

Ethan Hughes his goats out to

“Everything is too fast,” Kalmus said. “It’s obvious to a lot of people, but it’s a new revelation to me. There’s nothing more important in life than
relationships.”

This article was originally published on NBCNews.com
</item 57>

<item 58>
Digital twin market: Analyzing growth and 4 emerging trends (Iot Business News, 2023-11-18T16:01:30+00:00)
If not, what investments are required?

2. Data integration: How compatible are our current data sources and systems with digital twin technologies, especially in terms of sensor data (both physical
and virtual/soft)?

3. Interoperability concerns: As we use multiple software solutions across our operations, how important is interoperability between digital twin technologies
and our existing systems?
</item 58>

<item 59>
A provocative role for technologists in product innovation (TechCrunch, 2023-12-21T16:35:31+00:00)
Product design is in a moment of profound change and redefinition as technologies like artificial intelligence (AI) and spatial computing dramatically affect
computing experiences. AI, especially, may have only minor impacts on interface design but will significantly impact the holistic product or ecosystem
experience. Spatial computing, on the other hand, will change human-computer interactions and unmoor our understanding of what a computer is.

In this innovation cycle, product design requires a wider perspective of platforms and interconnections between technologies, creating a strong need for
technologists and designers to be in the process together.

For successful products and businesses, innovation is perpetual. There is a never-ending search to find the next new thing that enhances the user experience,
extends product reach, expands revenue, or all three simultaneously. Product design makes innovation less daunting and increases chances for success because it
is a multidisciplinary process with structures and frameworks to catalyze innovation. Technologists have a role in the process that expands beyond simply
validating the technology or concept, which is their customary responsibility.
</item 59>

<item 60>
The Steam Deck OLED improves much more than its screen (Polygon, 2023-11-09T18:00:00+00:00)
The OLED screen makes for a fancier Steam Deck, but it’s the battery life (and some tweaks throughout the design to carve out more of it) that lets Valve’s new
handheld truly deliver on its promise of a portable gaming PC.

All the tiny, delightful improvements of Steam Deck OLED

Since the original Steam Deck launched, Valve has been improving the hardware through updates — its team estimates around 300 to date. That will continue with
both the Steam Deck OLED and the original Steam Deck, the latter of which will get a fresh BIOS update to align itself with some of the former’s upgrades. The
original device will see some battery life improvement; just don’t expect the OLED model’s jump of 30-50%.

Some changes — even smallish ones — demand new hardware. And so, alongside the big improvements, Valve has made a gaggle of minor physical upgrades with its new
iteration.
</item 60>

<item 61>
How OpenAI's ChatGPT has changed the world in just a year (Engadget, 2023-11-30T14:00:50+00:00)
At the start of the year, ChatGPT was regularly derided as a fad, a gimmick, some shiny bauble that would quickly be cast aside by a fickle public like so many
NFTs. Those predictions could still prove true but as 2023 has ground on and the breadth of ChatGPT’s adoption has continued, the chances of those dim
predictions of the technology’s future coming to pass feel increasingly remote.

There is simply too much money wrapped up in ensuring its continued development, from the revenue streams of companies promoting the technology to the
investments of firms incorporating the technology into their products and services. There is also a fear of missing out among companies, S&P Global argues —
that they might adopt too late what turns out to be a foundationally transformative technology — that is helping drive ChatGPT’s rapid uptake.

The calendar resetting for the new year shouldn’t do much to change ChatGPT’s upward trajectory, but looming regulatory oversight might.
</item 61>

<item 62>
Dissecting impact of Israel-Hamas conflict on markets  (Business Line, 2023-10-14T15:20:36+00:00)
may again get impacted on account of higher input costs and higher freight and fuel costs.

Rural India is a key engine that is not firing at the moment. Valuations also are rich and do not offer margin of safety in the near to medium term. Near-term
attractiveness of equities will reduce, as investors will demand a higher risk premium. The Indian stock market will likely correct materially, as FIIs look to
withdraw funds from risk assets and seek safe havens in US Dollar, US treasuries offering high yields and Gold.

Sectors which will be negatively impacted include Petrochemicals, Oil Marketing, Paints, Packaging, Textiles and Chemicals.

The writer is Group President & Head - Institutional Equities, YES Securities India

SHARE Copy link

Email

Facebook

Twitter

Telegram

LinkedIn

WhatsApp

Reddit
</item 62>

<item 63>
Digital twin market: Analyzing growth and 4 emerging trends (Iot Business News, 2023-11-18T16:01:30+00:00)
The companies aimed to accelerate Siemens Xcelerator adoption and democratize new digital twin solutions using AWS IoT TwinMaker, a service intended to make
creating digital twins that incorporate multiple data sources faster and easier.

Hyperscalers and simulation companies

Simulation companies bring specialized expertise in creating accurate, high-fidelity models of physical entities, be it machinery, buildings, or entire
ecosystems. By partnering with a hyperscaler, simulation companies can harness these cloud services’ data storage and computational power to create more robust,
responsive, and accurate data twins that can be scaled and integrated seamlessly into broader IT ecosystems.

Example: In 2023, Ansys and Microsoft announced a partnership to help customers envision digital twins on a large scale. In cooperation with Tata Consultancy
Services, Ansys and Microsoft integrated Ansys’s Twin Builder’s physics-based simulation capabilities with Azure Digital Twin and IoT data to allow Twin Builder
users to run scenarios and obtain predictions on how their systems will behave.
</item 63>

<item 64>
Strategizing for sustainable development (Business World, 2023-11-05T11:26:10+00:00)
To this end, the first goal of the PDP is social transformation which includes, among others, sustained expenditure on social services, mainly education,
health, and social protection.

The first two goals of the PDP help attain the developmental objectives of efficiency and equity, which rest on the pillars of sustainability and resilience.
The third fosters societal resilience: an enabling environment encompassing institutions, macroeconomic stability, and the physical and natural environment.

Institutions are vital to economic acceleration, which is why the government’s steps to enhance the ease of doing business are most welcome. Infrastructure
development also enables an economy to sustain higher levels of growth, which, in turn, catalyzes yet more investment. The Public-Private Partnership (PPP) Act
is up for the signature of President Marcos and, if approved, is expected to further enhance the business atmosphere in mobilizing private resources for
infrastructure development.

The government aims to sustain its infrastructure program at 5-6% of GDP through 2028 amid a six-year medium-term fiscal framework.
</item 64>

<item 65>
The people who ruined the internet (The Verge, 2023-11-01T13:00:00+00:00)
In the beginning, the internet was seen as an improvement on the spirit of the public library. Here was an opportunity to transcend the gatekeepers controlling
who could publish a book, allowing mankind to fully connect and share knowledge. Instead, we have ended up in a situation arguably worse than before, where
nearly all online information runs through a single company, which assumes a veneer of civic utility, of impassive authority, when it is very much not a neutral
entity.

“There were so many true believers at Google in the early days,” Cutts told me. “As companies get big, it gets harder to get things done. Inevitably, people
start to think about profit or quarterly numbers.” He claimed that, at least while he was there, search quality always came before financial goals, but he
believes that the public underestimates how Google is shaping what they see, saying, “I deeply, deeply, deeply believe search engines are newspaper-like
entities, making editorial decisions.”
</item 65>

<item 66>
A tale of two research institutes (TechCrunch, 2023-10-01T13:51:56+00:00)
That’s at the root of the research we shared from the institute last week. Noted senior research scientist Benjamin Burchfiel:

We’ve seen some big progress with the advent of [large language models], using them to impart this high level of cognitive intelligence into robots. If you have
a robot that picks up a thing, now instead of having to specify an object, you can tell it to pick up the can of Coke. Or you can tell it to pick up the shiny
object, or you can do the same thing and do it in French. That’s really great, but if you want a robot to plug in a USB device or pick up a tissue, those models
just don’t work. They’re really useful, but they don’t solve that part of the problem. We’re focused on filling in that missing piece, and the thing we’re
really excited about now is that we actually have a system and that the fundamentals are correct.
</item 66>

<item 67>
Consistent policy is key to unlocking the climate tech boom, but the UK’s U-turn isn’t helping (TechCrunch, 2023-10-13T17:00:20+00:00)
If giants like Ford are feeling the frustration, imagine the mood at a small green tech startup.

So what’s the play? How can the government support those striving against an increasingly insecure (and insincere) backdrop?

The response of any tech company impacted by last week’s news surely has to be this.

First, we need a consistent macroeconomic policy. This has a major impact on startups raising and deploying capital into climate R&D. The global economic
contraction has made it difficult for these businesses to raise any money. Overall approaches to the economy have trickle-down effects on how we, as businesses,
make money and run our operations. Right down to salaries, which alone are hard to keep up with inflation-based pay rises.

The second is a consistent tax policy. One of the most critical things for startups is research and development (R&D) tax credits.
</item 67>

<item 68>
Steam Deck OLED review: It's just better (Engadget, 2023-11-09T18:00:38+00:00)
Playing the Steam Decks back-to-back highlighted another significant quality-of-life improvement: heat management. My palms have gotten toasty playing the OLED
model, but they haven’t broken a sweat like they often do with the original. The new fan may be larger, but it’s not any louder, and it clearly works a treat.

The Steam Deck OLED has a new Wi-Fi 6E module and improved antennas that should enable faster downloads for anyone with a compatible router. I don’t have a 6E
router or multi-gigabit Wi-Fi, but with a regular Wi-Fi 6 router, the top download speed I saw on the new Steam Deck was 562mbps, which was about 10 percent
faster than the old Steam Deck, and 10 percent slower than the speeds I get on my MacBook Pro. The device uses Bluetooth 5.3 and adds a dedicated antenna, which
should improve functionality when using Wi-Fi and Bluetooth at the same time.
</item 68>

<item 69>
Digital twin market: Analyzing growth and 4 emerging trends (Iot Business News, 2023-11-18T16:01:30+00:00)
Digital twin market snapshot

Data from our Digital Twin Market Report 2023–2027 indicates that 29% of global manufacturing companies have either fully or partially implemented their digital
twin strategies, marking a noticeable increase from 20% in 2020. Moreover, the proportion of these companies not contemplating the implementation of digital
twins appears to have reduced to 9% in 2023, down from 33.6% in 2020.

Supporting this trend, an analysis of job postings on SimplyHired suggests a growing demand for digital twin expertise. Postings mentioning “digital twin”
increased by 11% in October 2023 compared to just two years prior, while openings for most other tech topics declined in the same timeframe. Notably, among the
60 tech-related skill sets we tracked, digital twin-related skills experienced one of the most significant growths.
</item 69>

<item 70>
Discogs’ vibrant vinyl community is shattering (The Verge, 2023-10-07T14:00:00+00:00)
The vinyl renaissance has occurred in tandem with the growth of Discogs, making the site fairly integrated into any record business — regardless of whether a
business has a brick-and-mortar storefront. A major change to the site, then, could mean a major shift in the record market as a whole.

Underlying the sellers’ complaints is a kind of dismay, the feeling that what had previously been a safe haven for nerds to buy and sell $2 records is being
threatened — that one more corner of the internet that wasn’t yet a glossy behemoth designed to subsume and capitalize on your personal information was about to
collapse.

“When you get any kind of community built around a business, and you tweak that a little bit, you’re gonna make a lot of people upset,” says Martin. “This is
their Discogs, they built it.”
</item 70>

<item 71>
Hitting the Books: We are the frogs in the boiling pot, it's time we started governing like it. (Engadget, 2023-10-01T14:30:34+00:00)
A number of works outline the contours and dynamics of the current media ecology and what it does — Siva Vaidhyanathan’s Antisocial Media, Safiya U. Noble’s
Algorithms of Oppression, Geert Lovink’s Sad by Design, Shoshana Zuboff’s Surveillance Capitalism, Richard Seymour’s The Twittering Machine, Tim Hwang’s
Subprime Attention Crisis, Tressie McMillan Cottom’s writing on how to understand the social relations of Internet technologies through racial capitalism, and
many more. At the same time, there’s reasonable counter-discussion about how many of our problems can really be laid at the feet of social media. The research
on the impacts of social media on political dysfunction, mental health, and society writ large does not paint a neat portrait.
</item 71>

<item 72>
Tires are saving us — and killing us, too (The Verge, 2023-11-17T13:45:00+00:00)
In other words: less harmful rubber, more grip, better wear, and better range or fuel economy.

The molecular menace

Firestone’s IndyCar tires.

Drive long enough, and the well-defined tread patterns of even the most efficient tires will fade, slowly balding like a stressed-out environmental scientist’s
pate. It’s easy to imagine that the lost rubber simply disappears, but the truth is more terrifying.

Tires break down into tire and road wear particles, or TRWP. This black dust accumulates on roads mostly — but not permanently. When it rains, it is carried
away.

A recent Pew Charitable Trusts report found that 78 percent of ocean microplastics are synthetic tire rubber, which makes efforts to cut down on microfiber
pollution from our laundry seem a bit quaint.
</item 72>

<item 73>
X (formerly Twitter) is worst for disinformation, per EU analysis (TechCrunch, 2023-09-26T13:02:43+00:00)
Under Musk, X has pushed the use of an existing crowdsourced fact-checking feature (rebranded as Community Notes) which essentially seeks to outsource the issue
to a hands-length process of aggregating views from platform users, some of which may be appended as contextual notes to dubious tweets. At the same time the
erratic billionaire has set about removing signals Twitter users were previously able to rely on to help assess the quality of information tweets contained,
such as removing state-affiliated media labels from propaganda outlets and replacing legacy account verifications with pay-to-play.

X was contacted for a response to the EU’s analysis of the ratio of disinformation it’s spreading. It replied with an automated email reading: “Busy now, please
check back later.”
</item 73>

<item 74>
Hitting the Books: We are the frogs in the boiling pot, it's time we started governing like it. (Engadget, 2023-10-01T14:30:34+00:00)
The thing we’re jacked into and collectively creating seems more like a global endocrine system than anything we might have visualized in the years while
“cyber” was a prefix. This may seem a banal observation, given that Marshall McLuhan was talking about the global nervous system more than fifty years ago. We
had enthusiasm about cybernetics and global connectivity over the decades and, more recently, a revitalization of theory about networks and kinship and rhizomes
and all the rest. (The irony is that with fifty years of talk on “systems thinking,” we still have responses to things like COVID-19 or climate that are almost
antithetical to considering interconnected systems — dominated by one set of expertise and failing to incorporate the social sciences and humanities). So —
globally connected, yet divided into silos, camps, echo-chambers, and so on. Social media platforms are acting as agents, structuring our interactions and our
spaces for dialogue and solution-building.
</item 74>

<item 75>
Earnings week ahead: DocuSign, NIO, Broadcom, GameStop and more (Seeking Alpha, 2023-12-03T13:02:00+00:00)
The Seeking Alpha's Quant Ratings moved to a Hold recommendation just days before the earnings announcement. Meanwhile, Wall Street analysts maintain a Buy
rating on the stock.

Individual Trader, a Seeking Alpha author, suggests that MOMO's recent downtrend may be concluding, pointing to signs of a bottom forming. The analyst added
that the combination of cheap earnings and a high dividend yield makes it an appealing investment option.

Consensus EPS Estimates: $0.35

Consensus Revenue Estimates: $413.43M

Earnings Insight: The company has a track record of beating EPS and revenue estimates in 7 of the past 8 quarters.

Also reporting: Johnson Outdoors (JOUT), Canadian Western Bank (OTCPK:CBWBF), and more.
</item 75>

<item 76>
'We know far more about the deep ocean than the moon or Mars,' says explorer Jon Copley (Live Science: The Most Interesting Articles, 2023-09-28T11:01:16+00:00)
The shorter format is an opportunity to focus and update the information — there have been quite a few discoveries in lots of different aspects of deep sea
biology since I wrote "Ask an Ocean Explorer."

We know far more about the deep ocean and its inhabitants than about the moon or Mars, says Jon Copley. (Image credit: Giordano Cipriani via Getty Images)

SP: Research has made great strides in recent years, I'm sure. What are some of the most exciting, new discoveries you discuss in the book?

JC: We're finding out a lot more about how deep sea animals interact with each other and their environment. An area where we've seen a lot of interesting papers
over the past five years has been in sensory ecology — realizing how animals perceive their environment, how they respond to that, how they avoid being seen by
predators... It was nice to bring some of those together in a couple of the chapters.
</item 76>

<item 77>
Here’s how Rainforest, a budding Stripe rival, aims to win over software companies (TechCrunch, 2023-10-08T14:16:01+00:00)
13; Sardine, No. 16; and Tapcheck, No. 48.

CB Insights also released its Fintech 100 list, made up of the “most promising 100 fintech startups of 2023.”

Other items we are paying attention to:

The great Zelle pool scam

The Public platform offers everyday investors a slice of ‘Shrek’ catalog with quarterly payouts

Stockpile and Green Dot partner on debit cards for minors

Amex pilots biometrics in online checkout

Pie Insurance appoints Audra Foglietta as chief financial officer

Monzo picks Cash App vet Conor Walsh for US CEO

Folsom-based EV Life launches electric car loan to lower monthly payments

CLEAR launches reusable KYC solution

Funding and M&A

As seen in TechCrunch

Open banking led to a fintech boom — as Brite raises $60M, account-to-account payment grows

Recapitalization,
</item 77>

<item 78>
Tires are saving us — and killing us, too (The Verge, 2023-11-17T13:45:00+00:00)
Molden believes that what’s needed is better understanding. To that end, he’s recently created the Tyre Emissions Research Consortium, a LinkedIn group with
about 1,000 members. The intent is to break down the silos that individual researchers were working in.

Research into 6PPD replacements is ongoing, and the US Tire Manufacturers Association is also touting research into various ways to mitigate and reduce tire
debris pollution.

Given all that research is happening at an industry level, it’s easy to feel a little helpless about the role we’re all playing in contributing this pollution
to the environment when we’re just trying to get to work. Still, there are things that we can do to help minimize the environmental impact in the interim.

Molden suggests a few things: drive more slowly, drive more smoothly, and choose the right tires. According to Molden, the tires that your car was outfitted
with when new will provide the best wear characteristics.
</item 78>

<item 79>
Here’s how Rainforest, a budding Stripe rival, aims to win over software companies (TechCrunch, 2023-10-08T14:16:01+00:00)
Fintech firm Revio boosts community bank growth with $2.5M funding

SkyWatch acquires Droneinsurance.com

AP Automation Fintech Stampli announces $61M round led by Blackstone
</item 79>

<item 80>
The people who ruined the internet (The Verge, 2023-11-01T13:00:00+00:00)
He speculated that the company didn’t want the public to think too hard about how search works because that awareness “encourages regulators and makes people
realize, ‘Oh, there’s a lot of money here.’”

There has always been advertising and polemics from cranks, scammers, and liars. But now we see this stuff surfacing alongside truth, and we can’t tell the
difference. We move through our lives with a greater sense of distrust and fear and insecurity. At the end of the day, it’s Google’s world, and the SEOs are
only living in it.

And as much as I might hate the way the SEOs who don’t follow Google’s rules have altered my online experience, the reality is that most people running a
company will break whatever rules they are able to get away with breaking.
</item 80>

<item 81>
Bringing aqueous rechargeable zinc iodine batteries to the mainstream energy market (Advanced Science News, 2023-09-26T11:50:40+00:00)
This will include optimizing the production process of hydrogels as well as sourcing affordable raw materials and minimizing waste generated during the
manufacturing of these materials.

“Ensuring the safety and reliability of hydrogel-based batteries is also necessary,” Fan concluded. “Rigorous testing and evaluation of the potential
environmental impact of hydrogel electrolytes, from raw material extraction to disposal, are vital to meeting sustainability goals and gaining public trust.”

Reference: Peihua Yang, Hong Jin Fan, et al., Hetero-Polyionic Hydrogels Enable Dendrites-Free Aqueous Zn-I2 Batteries with Fast Kinetics, Advanced Materials,
(2023). DOI: 10.1002/adma.202306531

Feature image credit: danilo.alvesd on Unsplash
</item 81>

<item 82>
Check Point sees 'fantastic' year ahead even as rival report disappointing billings (Seeking Alpha, 2023-11-18T13:56:00+00:00)
The financial damage from cybercrimes will reach an astronomical $10.5 trillion by 2025. As global economies go, that would rank third behind only the U.S. and
China.

But what’s bad for global conglomerates and the average person could be an opportunity for cybersecurity firms like Check Point Software (NASDAQ:CHKP).

Even as rivals like Palo Alto Networks (PANW) and Fortinet (FTNT) cite an uncertain macroeconomic environment for weak billings forecasts, the need for
cybersecurity is clearly growing. Global cybercrime damage costs are expected to increase 15% annually over the next two years, according to Cybersecurity
Ventures.

“There’s never been a better time to be in cyber,” Check Point (CHKP) President Rupal Shah Hollenbeck said in a Zoom interview this week. “It’s fortunate in
that organizations are understanding the business value of cybersecurity in a really big way. Unfortunately, it’s because there are more hacks out there than
ever before.”
</item 82>

<item 83>
A provocative role for technologists in product innovation (TechCrunch, 2023-12-21T16:35:31+00:00)
The specifics of the process and technologies are only important as they pertain to how well they solve the problem, the costs to do so, and the overall end
user experience.

Product innovation is experimental and should not always be expected to yield productive results. It requires a learning curve and patience, as the outcomes are
often ambiguous and unknown. Business leadership can struggle with this perspective because it is indefinite (in terms of results and timelines), and it is
challenging to translate pure technology innovation into value creation. A gap opens between technology and product teams wherein technology teams strain to
articulate the capabilities and value of a technology innovation, leading to unfilled promises and the perception of “technology for the sake of technology” or
quips like “a solution looking for a problem.”

The current hype cycle in AI serves as a great concrete example. For technology or product executives, the challenge is how to do more than check the AI box —
it’s about how to meaningfully incorporate AI into a product. Instead of forcing a technology onto a product, the design process flows to the technologies.
</item 83>

<item 84>
Alexis Ohanian says he’s a ‘techno optimist,’ despite social media’s impact on society (TechCrunch, 2023-10-31T17:21:47+00:00)
But as for social media as a whole, of which Reddit would presumably play a part, Ohanian said it brings out the “worst parts of our nature in many ways.”
What’s more, he expressed worries about the desire for people to be first and win on whatever leaderboard a platform features, which then leads to a situation
where misinformation is able to spread.

Humans evolved trusting the faces & voices we knew around the campfire. The idea of believing something bc of experts/institutions you've never met is actually
new to our species. I visited @UVADemocracy + chatted with @karaswisher + @dkroy about what's next for social media. pic.twitter.com/PMBXi7T3vv — Alexis Ohanian
🇦🇲 (@alexisohanian) October 31, 2023

“Now, there’s so much pressure to be first, and UGC — user-generated content — will always win. It won’t always be right, though.
</item 84>

<item 85>
CEO David Baszucki’s mission to make Roblox a billion-player platform (The Verge, 2023-10-12T14:01:00+00:00)
People have to take bigger bets to succeed, and it’s getting harder and harder. I wanted to get your take, as someone who I would argue has defined the iPad
kids generation, in what their relationship with games is going to be in the future as the model continues to change.

“We have nothing near a bull’s-eye on AAA gaming”

DB: Internally, we have nothing near a bull’s-eye on AAA gaming. Internally, there’s always a struggle to have all of our engineers working on midrange Android
phones as a primary, very difficult platform. So I think our focus is on performance, on midrange, low-end devices, rather than the high-end. Over time, you
could imagine even those low-end devices start to support more and more realism, and it becomes easier to deploy on the cloud, have an existing social network,
and those kinds of things. So there may be some natural evolution but definitely nothing deliberate on our part.

Jay Peters: Hi. Jay Peters with The Verge.
</item 85>

<item 86>
Consistent policy is key to unlocking the climate tech boom, but the UK’s U-turn isn’t helping (TechCrunch, 2023-10-13T17:00:20+00:00)
One of the most critical things for startups is research and development (R&D) tax credits. This was a lifeline that gave small, research-intensive companies
months of budget runway every year, as it effectively saw them get a third of the money spent in R&D back. The government announced it would be scrapping that
last year, and it is only thanks to a lobbying effort spearheaded by the Startup Coalition that, at the last minute, a portion of that tax credit was able to be
preserved.

Which leads to the third and most important point: A consistent climate policy. The impact of not having one is playing out in real time, right now. Sunak’s
public U-turn doesn’t just undermine science and play into the hands of the climate skeptics. It also plows headlong into the future of any climate tech company
whose launch plans have to be aligned around decarbonization timelines. This will damage economic confidence. People will lose jobs. And action, alas, will be
further delayed.
</item 86>

<item 87>
Creation of quantum dots wins 2023 chemistry Nobel (Science News For Students, 2023-10-04T21:11:57+00:00)
“I tried to emulate his scholarship and his mentoring style as a professor myself when I came to MIT.”

Bawendi started working on quantum dots after meeting Brus. The two worked at Nokia Bell Labs, headquartered in Murray Hill, N.J. There, researchers needed
high-quality quantum dots to study the physics of nanoparticles.

“It wasn’t because I wanted to make the best quantum dots possible for application,” Bawendi said. “It was because we needed to make the best possible quantum
dots to study them.” It took years of trial and error to work out the method.

In this microscope image, quantum dots light up mouse intestines. Red and green represent proteins illuminated by fluorescing quantum dots. Provided by Thermo
Fisher Scientific. Image by Thomas Deerinck and Mark Ellisman/National Center for Microscopy and Imaging Research

Applications abound

Bawendi’s work made it possible to manufacture quantum dots with specific sizes — and therefore specific properties. This opened up a world of possible uses for
the dots.
</item 87>

<item 88>
The restaurant nearest Google (The Verge, 2023-10-26T13:00:00+00:00)
Google’s public documentation says it uses three categories to rank results that are local to a searcher: relevance, distance, and prominence. To improve local
ranking, Google encourages businesses to provide a trove of information on their profile. Owners should have basics like updated hours of operation and accurate
location details, but they should also respond to reviews, add photos, and even post individual items in stock to their Google page.

“I don’t think they’re really great marketing campaigns”

The prominence measure in Maps includes data from the web — links to the business, how the business ranks in traditional search, and press coverage, for
example. In this way, SEO impacts how a business appears in local search results, and news articles and links are one way Google tries to determine the
relevance of a page. (It’s why reporters’ inboxes are overrun with spammy requests to buy “guest posts” on our sites from marketers.)
</item 88>

<item 89>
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
</item 89>

<item 90>
Tires are saving us — and killing us, too (The Verge, 2023-11-17T13:45:00+00:00)
Truly sustainable tires are becoming a reality, but will it be enough?

Renewable rubber

Bridgestone’s “Wireless-In-Wheel” technology.

If you watched any IndyCar road course race this year, basically any of the half-dozen events where the drivers had to turn right as well as left, you might
have noticed some green flashes on those cars’ tires. It wasn’t just a visual flair to an otherwise visually dull part of the equation.

Those tires contained guayule, part of an agrarian prototype effort from Bridgestone, the supplier of spec tires for that series. It’s a high-profile
demonstration of a new domestically sourced, renewable source of rubber that augments other natural sources like that from the hevea tree and even the Russian
dandelion.

Truly sustainable tires are becoming a reality, but will it be enough?

Bridgestone’s Bill Niaura, executive director of sustainable innovation and circular economy, says guayule is a drop-in replacement with many potential
advantages. Chief among them?
</item 90>

<item 91>
Fundamental Investing: The Art of Relative Valuation (Business Line, 2023-10-14T15:38:28+00:00)
Enterprise value multiples

Enterprise value refers to total value of a company/business. This total value as perceived by the market is represented by the sum of its market cap + net debt
(includes minority interest). What works in the case of EV is that it helps in doing a capital-agnostic analysis of a company. Whether a company is funded only
with equity, or a combination of equity and debt, the total value of the business is the same. Sources of funding don’t matter.

Using EV, the value of equity (share price) is derived from the value of the business. Since the capital structure of companies varies significantly, an EV
approach enables valuing them on similar terms. One can arrive at the value of the business first and then subtract net debt, to arrive at the equity value. The
advantage with EV-based metrics is that you have more options to value a company.

Bear in mind, valuation accuracy is better the lower down the P&L and cash flow statement one can get to.
</item 91>

<item 92>
A provocative role for technologists in product innovation (TechCrunch, 2023-12-21T16:35:31+00:00)
Before discussing the nontraditional ways technologists participate in product innovation, let’s conceptually examine innovation and product design.

The word innovation has a simple meaning — to introduce something new or a novel method of doing something — yet we frequently inflate it to mean something
magical, grandiose, and world-changing. Innovation can just as easily be mundane and straightforward. The key to innovation is being “new.” The “new” can be
localized to a team, product, process, or business unit. The “novel” can be well-known and established practices not incorporated into your workflow or product.
Sometimes, innovation comes from closing small gaps and isn’t always a grand eureka moment.

Instead of forcing a technology onto a product, the design process flows to the technologies. In this way, the technology becomes a natural solution.

Product design is a process and not a discipline or deliverable. It is (understandably) easy to limit the scope of product design to color choices, content
layout, and aesthetics.
</item 92>

<item 93>
Pebble, the Twitter alternative previously known as T2, is shutting down (TechCrunch, 2023-10-24T16:00:41+00:00)
Not enough conversation.”

There were other things that may have hurt Pebble’s traction, too, including its lack of a native mobile app. As T2, the startup prioritized building for the
web to be agile and more flexible, but lost out on the opportunities for discovery driven by the app stores. Notes Greer, “that might have been a mistake.”

In retrospect, Cselle also questions if the rebranding from T2 to Pebble may have been an issue.

“I’m wondering if the Pebble rebrand had actually softened the value prop[position] because T2 just encapsulated it so much — that it was really duplicative [of
Twitter],” he says.

Like most startup shutdowns, the answer as to “why” is not any one thing but a combination of factors. For Pebble, that’s certainly true.
</item 93>

<item 94>
Hitting the Books: We are the frogs in the boiling pot, it's time we started governing like it. (Engadget, 2023-10-01T14:30:34+00:00)
Even worse, the system is addictive, with notifications delivering hits of dopamine in a part of what historian and addiction expert David Courtwright calls
“limbic capitalism.” Society has more or less sleepwalked into this outrage-industrial complex without having a real analytic framework for understanding it.
The tech platforms and some research groups or think tanks offer up “misinformation” or “disinformation” as the framework, which present the problem as if the
problem is bad content poisoning the well, rather than the structure itself being rotten. As Evgeny Morozov has quipped, “Post-truth is to digital capitalism
what pollution is to fossil capitalism — a by-product of operations.”
</item 94>

<item 95>
Gen Z just saw the worst war in Israel in 50 years break out all over the internet, but they were raised on 'disturbing images' (Fortune,
2023-10-10T20:17:09+00:00)
That’s why Gen Z is more concerned with sustainability than any generation before them. Just look at Greta Thunberg: The 20-year-old has become one of the
best-known environmental activists, famously speaking at the United Nations in 2019 with scathing words for world leaders:

“You have stolen my dreams and my childhood with your empty words. And yet I’m one of the lucky ones,” Thunberg said. “People are suffering. People are dying.
Entire ecosystems are collapsing. We are in the beginning of a mass extinction, and all you can talk about is money and fairy tales of eternal economic growth.
How dare you!”

Gen Z in the workplace

By 2030, Gen Z will account for nearly one-third of the U.S. workforce, but they’re already radically redefining the meaning of work.
</item 95>

<item 96>
The people who ruined the internet (The Verge, 2023-11-01T13:00:00+00:00)
Or maybe sacrifice his firstborn?

The algorithm is just too opaque, too complicated, and too dynamic, making it easy for scammy SEOs to pretend they know what they’re doing and difficult for
outsiders to sort the good SEOs from the bad. To make things even more confusing for, say, a small business looking to hire someone to improve their Google
ranking, even a talented SEO might need a year of work to make a difference, perhaps implying a good SEO was a scammer when in fact, the client was just being
impatient or refusing to implement essential advice. “There’s a great deal of effort that’s required to do things to move the needle, and a lot of companies
aren’t willing to put out the money for that, even though it may be worthwhile in the long run,” said John Heard, a longtime SEO based in Kansas.

Of course, some people bristled at the very suggestion that the industry is filled with con artists. “There are a lot of scammers in every single business.
</item 96>

<item 97>
Reliance Industries: With the stock having underperformed Nifty 50 in last three years, is it time to buy? (Business Line, 2023-12-09T13:15:42+00:00)
Reliance Jio: For one, with Reliance Jio emerging as the largest telecom services company in what is largely a duopolistic market (given survival issues at
Vodafone Idea) in India, the growth potential remains strong as 5G will drive advances over the next few years and new 5G enabled use cases will create guzzling
growth in data consumption, providing scope for higher ARPUs. Reliance Jio has offerings across the spectrum of wireless, wireline/broadband, enterprise/cloud
services and allied retail/enterprise digital offerings that make its services sticky for customers.

In such a scenario, its dominant position in telecom along with second player Bharti Airtel is likely well entrenched for the foreseeable future in India’s
digital ecosystem. These factors position it advantageously to sustain or increase its operating margins in a growing industry.
</item 97>

<item 98>
Tires are saving us — and killing us, too (The Verge, 2023-11-17T13:45:00+00:00)
Track tires are pushed to their limits, resulting in better products for the road. In time, at least.

Many manufacturers have a self-imposed deadline for a shift to renewable sourcing for materials. Dunlop is promising 40 percent of its tires will be renewable
by the end of this decade and 100 percent by 2050. Bridgestone’s goal is also 2050 but is introducing models now with an increased focus on sustainability, like
the Turanza EV, made of 50 percent renewable and recycled materials.

How all of this factors into each manufacturer’s specialty blends is complicated, but generally, it breaks down like this:

“Natural rubber and synthetic rubber each represent about 25 percent of materials used in tire manufacturing. Fillers, primarily carbon black and silica,
represent an additional 25 percent,” Bridgestone’s Niaura says. “The remaining percentage consists of steel, textiles, oils, resins, and other ingredients used
to cure the tire or serve as anti-degradants.”
</item 98>

<item 99>
European consumer groups band together to fight Meta’s self-serving ad-free sub — branding it ‘unfair’ and ‘illegal’ (TechCrunch, 2023-11-30T05:00:57+00:00)
In the latter case its social networks, Facebook and Instagram, were designated as very large online platforms (VLOPs) earlier this year. And, since late
August, they’ve been expected to be compliant with that digital rulebook.

Both pan-EU laws put restrictions on the use of personal data for advertising — explicitly requiring consent is obtained from users for such a purpose; and that
consent must be as easy to withhold as to affirm. So one issue the Commission — which is the sole enforcer of the DSA on VLOPs — might weigh in in the coming
months on is whether clicking accept vs digging out a credit card to pay a monthly charge are equivalently easy.

The regulation also contains provisions which are intended to combat unfair/deceptive design, such as targeting choice interfaces that make it “more difficult
or time-consuming” to pick one option over another.
</item 99>

<item 100>
Hitting the Books: We are the frogs in the boiling pot, it's time we started governing like it. (Engadget, 2023-10-01T14:30:34+00:00)
To understand the dynamic, we need to take a closer look at the concept of energy democracy, as generally understood by the climate movement, and its tenets:
renewable, small-scale systems, and community control. The bitter irony of the current moment is that it’s not just rising authoritarianism that is blocking us
from good futures. It’s also our narrow and warped conceptions of democracy that are trapping us.

This article contains affilate links; if you click such a link and make a purchase, we may earn a commission.
</item 100>

<item 101>
The people who ruined the internet (The Verge, 2023-11-01T13:00:00+00:00)
Ray seemed like the most reasonable person I had spoken to so far. Sure, she called herself a “thought leader,” and yes, sure, she had changed her last name to
improve her personal branding by more closely associating herself with her grandmother’s uncle, the artist Man Ray. Maybe some people would say that’s the kind
of absurd behavior that merits being attacked by an alligator, but I was beginning to come down on the side of the SEOs, who seemed to have a lot less agency
than I’d first imagined.

Google had started with a noble cause: trying to make the internet easier to navigate at scale. The company did accomplish that goal, but in doing so, it
inadvertently and profoundly changed how the internet looked. The problem lay in Google trying to be an objective and neutral arbiter of an information
landscape that was meant to pretend it did not exist. You cannot design a free, automated system to help people find information without some people trying to
game that system.
</item 101>

<item 102>
'We know far more about the deep ocean than the moon or Mars,' says explorer Jon Copley (Live Science: The Most Interesting Articles, 2023-09-28T11:01:16+00:00)
When water is warmer, the metabolism of things living in the water runs faster and they use up oxygen more quickly, so that makes the problem even worse. And
thirdly, we know that the currents carrying oxygen down to the deep ocean are weakening , because melting ice sheets are making the water fresher and blocking
the formation of dense water than sinks.

Those currents take centuries to complete their journey, which means the changes we have already made are going to carry on being felt for centuries. The deep
ocean is already on track to have 10% less oxygen overall globally than it did in preindustrial times by 2400. It's hard to predict what the knock-on effects
are going to be, but they are going to be widespread and they are coming.

SP: You dedicate much of your time to communicating deep sea science with lay audiences. Why is that so important to you?

JC: I enjoy talking to people about the deep sea because it's not somewhere we think about every day.
</item 102>

<item 103>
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
</item 103>

<item 104>
Tires are saving us — and killing us, too (The Verge, 2023-11-17T13:45:00+00:00)
The bad news is that we’re still going through more tires than ever. Harrigle says we scrap 250 million tires every year in North America. Again, about half are
burned for fuel.

But there are other solutions. Recycling is one, but reuse is better, a process called retreading. Retreading itself is nothing new, but while it’s generally
fallen out of favor for consumer tires, on the industrial side of things, it can be a huge cost-saver — and environment-saver, too.

Jason Roanhouse, VP of North American Bandag operations at Bridgestone Mobility Solutions, says that the company’s retread business has saved 300 million tires
from being thrown out, worth roughly 4 billion gallons of oil.

Future tires

While efforts to find sustainable replacements for tire manufacturing compounds continue, as does research into what today’s compounds do to our health, many
manufacturers are trying to change the equation altogether.

A near-future example is the Michelin Uptis, a non-pneumatic tire.
</item 104>

<item 105>
A provocative role for technologists in product innovation (TechCrunch, 2023-12-21T16:35:31+00:00)
Instead of forcing a technology onto a product, the design process flows to the technologies. In this way, the technology becomes a natural solution.

As experts on a technology or technology stack, we can communicate abstract insights or contribute in more conceptual contexts. Technologists add value to the
product design process by sharing their expertise on a technology’s characteristics. Designers use this information to shape and exploit technologies in the
visual and interaction design process. In this way, technologists inform new interaction models, interface metaphors, and product channels. This involvement
gives confidence and conviction to the promises of design.

Think of digital technologies as a material like paint, stone, or wood. For artisans to create with materials, they must understand the material’s ontology and
phenomenology. An artist must know the differences between oil, acrylic, or watercolor paints because each material has different properties that affect how and
what can be created. Technologists must “find the grain” of a technology.
</item 105>

<item 106>
Digital twin market: Analyzing growth and 4 emerging trends (Iot Business News, 2023-11-18T16:01:30+00:00)
By the IoT Analytics team.

A new report from IoT Analytics highlights eight notable trends helping to advance and promote digital twins.

Four of these trends are discussed in detail in this article. These trends are shaping the future of the digital twin market and influencing investment
priorities for companies across various industries.

Key insights:

According to our Digital Twin Market Report 2023–2027, the digital twin market is expanding, with a projected CAGR of 30% between 2023 and 2027.

29% of global manufacturing companies have either fully or partially implemented their digital twin strategies. Further, job posts related to digital twins have
increased by 11% compared to October 2021, while openings for other tech topics have declined in the same timeframe.

The report notes eight notable trends helping to advance and promote digital twins, four of which are discussed in this article.
</item 106>

<item 107>
The people who ruined the internet (The Verge, 2023-11-01T13:00:00+00:00)
I mean, have I even mentioned that they call themselves “SEOs”? Really. They say things like, “As the SEO, my job is to get more traffic.” This title feels
thirsty to be seen as similar to a CEO, to be taken seriously. And compared to the rest of the tech world, SEO has always lacked a certain glamor or a certain
messiah complex. Case in point: while many of the tech CEOs claiming to save the world these days live in Miami, the alligator party was an hour up the coast in
Fort Lauderdale.

“The SEO people are just trying to make money,” said Peter Kent, the author of several dozen explanatory tech books, including SEO for Dummies and Bitcoin for
Dummies. “The cryptocurrency people are trying to make money, but they’re also trying to overthrow, you know, the existing system.”

Kent has done his fair share of SEO jobs but also has something of an outsider’s perspective.
</item 107>

<item 108>
Consistent policy is key to unlocking the climate tech boom, but the UK’s U-turn isn’t helping (TechCrunch, 2023-10-13T17:00:20+00:00)
For entrepreneurs, innovators and businesses to thrive and unlock the economic potential that comes from creating new industries, we need a consistent approach
from the government.

I care about this because, as Americans who chose to build a biocatalyst engineering company here in the U.K., we’re acutely aware of the impact such a reversal
of policy has on every stage of our sector’s existence. All major technological innovation ultimately comes from government support at the very beginning. We
wouldn’t have affordable solar panels, microchips, mobile phones or the internet without government funding, government subsidies, government encouragement and
government infrastructure. You can’t scale technology that is going to make a considerable impact without upfront capital to match.

In January of this year, Chancellor Jeremy Hunt unveiled a long-term vision to grow the economy, saying, “I want the world’s tech entrepreneurs, life science
innovators and clean energy companies to come to the U.K. because it offers the best possible place to make their vision happen.”
</item 108>

<item 109>
Nobel Prize winner shocked by early morning phone call from Sweden: 'It was ringing during the night, but I didn’t answer it because I’m trying to get some
sleep, basically' (Fortune, 2023-10-04T21:15:43+00:00)
“I certainly was not expecting this,” Brus said.

Brus said he was glad to see recognition for the area of chemistry he practices. The practical applications of quantum dots, like creating the colors in
flatscreen TVs, are something he was hoping for when he started the work decades ago, he said.

“Basic research is extremely hard to predict exactly how it’s going to work out,” Brus said. “It’s more for the knowledge base than it is for the actual
materials. But in this case, it’s both.”

Ekimov is the former chief scientist at Nanocrystals Technology, a company based in New York where he started working in 1999. The Swedish academy credited him
with demonstrating in the early 1980s that the size of copper chloride nanoparticles affected the colors in glass.

“It was really nice that we got it after 40 years of work,” Ekimov told the AP.
</item 109>

<item 110>
Cruise hits the brakes on driverless, UAW makes progress and more EV backpedaling (TechCrunch, 2023-10-30T10:15:24+00:00)
Notable reads and other tidbits

Autonomous vehicles

Waymo driverless vehicles are now available through the Uber app, starting with Phoenix. The launch comes five months since the two companies announced a
multi-year agreement for the autonomous vehicle service to be accessed via the Uber app.

Electric vehicles, batteries & charging

Ford is delaying about $12 billion in planned investments on EVs, including construction of a second battery plant with joint venture partner SK On due to
softening demand for higher-priced premium electric vehicles. While EV sales have grown, consumers aren’t willing to pay a premium for an EV over a gas or
hybrid vehicle. That price pressure has squeezed profits, and in the case of Ford’s EV business caused losses to grow.

General Motors and long-time partner Honda have ended plans to build millions of affordable and smaller electric vehicles as the automakers come to terms with
high interest rates and battery costs coupled with softening EV demand. Anyone spotting a trend here?
</item 110>

<item 111>
Reliance Industries: With the stock having underperformed Nifty 50 in last three years, is it time to buy? (Business Line, 2023-12-09T13:15:42+00:00)
While it’s up in the air as to whether green energy investments will reap same dividends as RIL’s telecom and retail forays, the good thing for investors is
that market is hardly assigning any value to this business at current levels. Hence, there is scope for significant upside down the years from this business if
the company repeats the success it has had in its other businesses.

Valuation

Reliance Industries currently trades at 24 times its trailing twelve-month earnings. While this is above RIL’s pre-Covid three-year average valuation of around
20 times, given growth delivered by telecom and retail businesses post Covid, there is scope for further re-rating.

SOTP: Reliance Retail Ventures, which is the flagship company, is currently valued at about $100 billion (₹8.3 lakh crore), based on recent transactions. RIL
has an 83 per cent stake in it.
</item 111>

<item 112>
Fundamental Investing: The Art of Relative Valuation (Business Line, 2023-10-14T15:38:28+00:00)
The stock would have been easily missed if PE was the metric used to spot the performers.

Hence EV-based metrics are options to consider as well when equity-based valuation multiples do not give a clear picture. Where even EBITDA multiples are not
clear, as was the case with many new-age company IPOs that were reporting losses even at the EBITDA level, investors have no option but to go further up the P&L
to metrics like EV/revenue, or even outside of P&L to use metrics like EV/subscriber.

As we mentioned earlier, relative valuation represents a number backed by a credible and well-validated story. Hence, you can use non-P&L multiples. So when you
compare companies and invest in one based on EV/Subscriber, there must be a credible story backing future monetisation of the subscriber in a profitable manner.
But do bear in mind, the risks are higher and so may be the rewards or pain as the case may be. When the risks are higher, you must apply a higher margin of
safety before choosing the stock.
</item 112>

<item 113>
Check Point sees 'fantastic' year ahead even as rival report disappointing billings (Seeking Alpha, 2023-11-18T13:56:00+00:00)
Palo Alto (PANW) said it nonetheless sees demand for its products.

Earlier this month, Fortinet (NASDAQ:FTNT) got a slew of analyst downgrades over a disappointing fourth-quarter outlook.

The near- to medium-term is uncertain after disappointing results, Cantor Fitzgerald said. Stifel, which likes the company, said moving parts will take time to
play out and shares are expected trade sideways in coming quarters.

The future

Check Point (CHKP) has made three recent acquisitions to expand its offerings.

It has also invested in R&D and launched new products, like the Rugged Industrial Control Systems Gateway, which provides artificial intelligence security and
deployments in harsh environments. Other new offerings include Playblocks, which extends the reach of siloed security systems to stop attacks across products,
people and processes.
</item 113>

<item 114>
Earnings week ahead: DocuSign, NIO, Broadcom, GameStop and more (Seeking Alpha, 2023-12-03T13:02:00+00:00)
After surpassing expectations in Q2, the company guided Q3 revenue to between $687M and $691M and boosted its full-year sales guidance to $2.73B to $2.74B from
prior expectations of $2.71B and $2.73B. Seeking Alpha author The Asian Investor points out that DocuSign's net dollar retention rate is decreasing and top-line
growth is slowing. A drop below 100% could potentially trigger a negative stock catalyst, the analyst argued, as shares have historically been volatile after
earnings. Wall Street analysts are adopting a cautious stance on the stock with a Hold rating, in contrast to the optimistic recommendation of a Buy from
Seeking Alpha's Quant Rating system. Consensus EPS Estimates: $0.63

Consensus Revenue Estimates: $690.12M

Earnings Insight: The company has beaten EPS estimates in 7 of the past 8 quarters and revenue in 100% of those reports.
</item 114>

<item 115>
Creation of quantum dots wins 2023 chemistry Nobel (Science News For Students, 2023-10-04T21:11:57+00:00)
One useful quality that changes with a quantum dot’s size is its color. Usually, “if you want to make different colors with molecules, you would choose a new
molecule,” Linke said. That is, a new set of atoms arranged in a different structure.

But changing a quantum dot’s size can change its color without changing its molecules. Quantum dots give off fluorescent light of different colors when they are
bathed in laser light. Smaller dots give off bluer light. Bigger dots give off redder light.

Dots of the same size made from different materials may give off slightly different colors. Quantum dots are usually made from semiconductors. Such materials
include graphene, selenite or metal sulfides. By adjusting the sizes and materials of quantum dots, chemists can alter their properties for a huge range of
uses.

Possible after all

Scientists suspected that nanoparticles’ sizes could alter their properties nearly a century ago. But at the time, it seemed impossible to actually make such
particles.
</item 115>

<item 116>
CEO David Baszucki’s mission to make Roblox a billion-player platform (The Verge, 2023-10-12T14:01:00+00:00)
Jay Peters: Hi. Jay Peters with The Verge. You mentioned walled gardens in terms of PlayStation and Xbox, but I kind of feel like Roblox is its own walled
garden. We see lots of other shared virtual experience apps like Fortnite or Meta’s Horizon Worlds. Is there any chance or any thinking on some kind of
interoperability between all that stuff?

DB: I think there are two types of interoperability. One would just be on valuable items like a pair of shoes from Nike and whether the NFT supports the
interchange. That may not be a 3D graphical technical spec; that may be a little bit more of a cloud ownership spec. I think that this genre is evolving so
quickly to network hundreds of people to have realistic 3D. Are my shoes ultimately made of leather? Do they actually bend and flex? The technology is going to
go so quickly here that any 3D interchange is going to be almost like a five-year-old file format.
</item 116>

<item 117>
Merck, Novo Nordisk, Gilead, Biogen and more: Here are the investment opportunities in global Big Pharma (Business Line, 2023-11-18T14:00:36+00:00)
The US is the largest pharmaceutical market in the world. By virtue of its size, its ideal IP protection laws, and deep-pocketed insurers, most of the
cutting-edge innovation in pharma tends to be concentrated here. For investors and general readers alike, one should be abreast of the latest pharmaceutical
innovation taking place overseas. Will a weight loss pill be a reality? When will HIV be cured? What is the future of cancer treatments?

Indian investors can access growth in manufacturing, banking, commodity, services or even IT in Indian markets; but for cutting-edge tech and pharmaceutical
exposure, the US is the place to look to.

Here, we highlight the largest unmet needs in medicine currently being addressed by US Big Pharma, such as Merck, Gilead, Eli Lilly, and also by big players
based in Europe — Novo Nordisk and Roche.

We also lay down the basic framework for investing in or assessing US pharma and the stocks that are in focus currently.
</item 117>

<item 118>
Discogs’ vibrant vinyl community is shattering (The Verge, 2023-10-07T14:00:00+00:00)
Discogs is a fairly clunky, definitely old-fashioned website devoted to even older technology: a vestige of an earlier, more idyllic internet that has spent the
last decade walking the record-needle-thin line between 2020s algorithmically driven tech monolith and niche unprofitable obscurity.

A big part of its ability to walk that line is the passion of its user base. Sellers have to submit a record’s information if it’s not already in the database
in order to sell it — that’s how the database has become so complete. And many entries, even for deep obscurities, are fastidious: album covers and liner notes
are scanned for inclusion and album credits are fleshed out with hyperlinks that are almost more useful and thorough than the Wikipedia equivalent, plus reviews
by devotees. There is even a lively forum where all of these details get litigated. It is an insular community in many ways. But it is also, and has always
been, a money-making endeavor for both Discogs and the sellers who use it.
</item 118>

<item 119>
The Steam Deck OLED improves much more than its screen (Polygon, 2023-11-09T18:00:00+00:00)
Valve will be selling three models:

$649 - 1 TB OLED (up from 512 GB)

$529 - 512 GB OLED (up from 256 GB)

$399 - 256 GB non-OLED Steam Deck (up from 64 GB)

Plus, for a limited time, the company will offer a special edition 1 TB Steam Deck OLED made with a translucent shell for $679 — only in the U.S. and Canada.
Though let’s be real: This thing will sell like hotcakes and Valve will reconsider the definition of “limited supply.” Have I considered ordering one of these
limited editions? Yes. But I am also practicing restraint. Like, how many Steam Decks should one human have?

I suppose that’s the question, really. If you already have a Steam Deck, is the OLED model technically an incremental improvement? Yes. But you might find that
the screen and the battery justify the double dip.
</item 119>

<item 120>
Keep Labs’ smart storage redefines medication management (TechCrunch, 2023-10-04T19:24:25+00:00)
Wilkins continues to talk to customers. The company has an active beta program with 150 users, and he calls the top 10 users weekly to better understand their
usage. He’s discovered people are now using their Keep for other critical items like keys, passports and cash. He believes these additional use cases show users
trust the device.

With Wandzura leading the company and with gobs of customer feedback, Keep Labs started exploring an enterprise offering focused on medication adherence along
with harm reduction.

The company became part of the McKesson Digital Health Network in Canada to provide real-time data about whether patients are taking their medication. Keep Labs
also has a partnership with Savvy Cooperative to give away free Keep devices to patients who are living with chronic conditions. These partnerships provide an
invaluable feedback loop of front-line patients interacting with their devices.

“Let’s make it super easy to deploy to individuals who need support,” Wilkins said.
</item 120>

<item 121>
The Steam Deck OLED improves much more than its screen (Polygon, 2023-11-09T18:00:00+00:00)
When we award the Polygon Recommends badge, it’s because we believe the recipient is uniquely thought-provoking, entertaining, inventive, or fun — and worth
fitting into your schedule. If you want curated lists of our favorite media, check out What to Play and What to Watch .

It appears, at first glance, that Valve cribbed from Nintendo’s playbook with the Switch OLED, for which Nintendo upgraded the device’s screen but not its guts.
In terms of raw power, the Steam Deck OLED is identical to the original Steam Deck. Valve says this synchronicity is meant in part to continue to provide
developers with a single goal when optimizing their games — though it promises that the Steam Deck 2 (which the company hopes to release in two to three years)
will have a generational power leap.

For those who haven’t tried a Steam Deck, though, I wouldn’t wait for its sequel. Because while Valve hasn’t upped the horsepower, it has improved practically
everything else.
</item 121>

<item 122>
Digital twin market: Analyzing growth and 4 emerging trends (Iot Business News, 2023-11-18T16:01:30+00:00)
Considerations for digital twin vendors

3 questions digital twin vendors should ask themselves based on research findings discussed in this article:

1. Sustainability goals: Given the emphasis on sustainability and the role of digital twins in achieving it, is my company’s digital twin solution well-equipped
to support sustainability objectives? Are there new features we need to develop?

2. Interoperability: Is our digital twin solution currently designed to be interoperable with other systems and technologies, especially those from different
vendors?

3. Product development: How aligned is our product development roadmap with the emerging trends highlighted in the report, especially around end-user and
technological advancements?

Considerations for adopters

3 questions adopters should ask themselves based on research findings discussed in this article:

1. Infrastructure readiness: Do we have the necessary infrastructure and resources in place to support the deployment and effective use of digital twins? If
not, what investments are required?

2.
</item 122>

<item 123>
Earnings week ahead: DocuSign, NIO, Broadcom, GameStop and more (Seeking Alpha, 2023-12-03T13:02:00+00:00)
Also reporting: Lululemon Athletica (LULU), Dollar General Corporation (DG), Ciena Corporation (CIEN), Smartsheet (SMAR), Vail Resorts (MTN), Planet Labs PBC
(PL), Guidewire Software (GWRE), The Cooper Companies (COO), HashiCorp (HCP), Lakeland Industries (LAKE), Greif (GEF), Liquidity Services (LQDT), GMS (GMS),
Methode Electronics (MEI), Hooker Furnishings Corporation (HOFT), DLH Holdings (DLHC), SecureWorks (SCWX), and more.

Friday, December 8

Hello Group (NASDAQ:MOMO) will release its Q3 earnings results before the opening bell on Friday. Following upbeat Q2 results, the company saw a softer Q3 and
anticipated a drop in revenues of 10.3% to 7.2% Y/Y.

The Seeking Alpha's Quant Ratings moved to a Hold recommendation just days before the earnings announcement.
</item 123>

<item 124>
Earnings week ahead: DocuSign, NIO, Broadcom, GameStop and more (Seeking Alpha, 2023-12-03T13:02:00+00:00)
Broadcom (AVGO) Broadcom (AVGO) is set to announce its Q4 results after Thursday's closing bell. The California-based semiconductor company has seen its shares
surge over 67% this year, fueled by the AI wave. This growth far outpaces the broader market, underscoring the company's robust position and resilience in the
current economic climate. On Friday, Broadcom announced plans to let go of 1,300 California-based VMware employees following the completion of its
multi-billion-dollar acquisition of VMware on November 22, marking a significant step in its $61B cash-and-stock diversification strategy from semiconductors to
the cloud. Meanwhile, on Wednesday, a report surfaced that Broadcom (AVGO) is evaluating strategic alternatives for VMware's End-User Computing and Carbon Black
cybersecurity units. The consensus rating among sell-side analysts maintains a Buy stance, while Seeking Alpha's Quant Rating system transitioned to Strong Buy
from Hold in mid-November.
</item 124>

<item 125>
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
</item 125>

<item 126>
Reliance Industries: With the stock having underperformed Nifty 50 in last three years, is it time to buy? (Business Line, 2023-12-09T13:15:42+00:00)
In fact, based on value assigned to this segment by analysts, its overall contribution to RIL’s valuation has not changed much from around the $75 billion it
was estimated to be valued at when stake sale talks with Saudi Aramco were ongoing in 2019. Scope for increase in value in the medium term can arise from the
company’s expansion in the petrochemicals business.

The E&P business is small relative to overall size of Reliance. Analyst estimates for its value accounts for less than 10 per cent of overall RIL value.

Next big thing

Historically any business that RIL has put its weight behind has ended up being one of the largest players in the field and also managed to create a lot of
shareholder wealth.

On these lines, RIL has identified green energy as its next growth opportunity.
</item 126>

<item 127>
The people who ruined the internet (The Verge, 2023-11-01T13:00:00+00:00)
“It’s because they don’t have the real expertise.” Clay is an avuncular man with a mustache who is often credited with coining the phrase “search engine
optimization” and is therefore called “the father of SEO.” He told me his agency never hires an SEO with less than a decade of experience.

“I don’t know if you can trust anything you read online.”

Though Google publishes guidelines explaining how to do better in search (“Make your site interesting and useful”), the exact formula for how and why one
website gets placed over another is top secret, meaning that SEO involves a lot of reverse engineering and guesswork. With no clear chain of cause and effect
around why a site’s ranking has changed, a less talented practitioner can take on the mien of a premodern farmer, struggling to figure out how to make it rain.
Should he do that dance he did last year the night before it poured? Or maybe sacrifice his firstborn?
</item 127>

<item 128>
The people who ruined the internet (The Verge, 2023-11-01T13:00:00+00:00)
It was easy: buy links that led to your site and watch your ranking in Google’s results rise.

I came to understand that, since the dawn of the internet, there have been people attempting to manipulate search and then people decrying those manipulations
as the end of search’s ability to be useful. It works in cycles. People doing SEO find loopholes in the algorithm; critics complain about search results; search
engines innovate and close the loopholes. Rinse, repeat.

Before our current moment of widespread disillusionment with online information, the rise of SEO had reached a breaking point multiple times. In 2003, as Google
approached the deadline to disclose pertinent business information leading up to its IPO, the company quietly released an update cracking down. By 2011, SEO was
once again oppressively pervasive. TechCrunch published a story called “Why We Desperately Need a New (and Better) Google,” which argued that “Google has become
a jungle: a tropical paradise for spammers and marketers.”
</item 128>

<item 129>
Digital twin market: Analyzing growth and 4 emerging trends (Iot Business News, 2023-11-18T16:01:30+00:00)
This definition captures a macro concept of digital twins, but our report and previous article present a three-dimensional, cuboid model to help classify
digital twins so apple-to-apple comparisons can be made. Each axis of the cuboid represents one dimension of a digital twin:

1. Life cycle phase: The X-axis represents the six life cycle phases a digital twin is used for, from design to decommissioning.

2. Hierarchical levels: The Y-axis represents a digital twin’s five hierarchical levels, from information to multi-system.

3. Use/purpose of implementation: The Z-axis represents the seven most common uses for digital twins, such as simulation and prediction.

Based on this model, there are 210 potential combinations (5 x 6 x 7 = 210); however, our research indicates that many digital twin initiatives are tailored to
multiple combinations.
</item 129>

<item 130>
Earnings week ahead: Amazon, Microsoft, Alphabet, Meta, Ford, GM and more (Seeking Alpha, 2023-10-22T12:13:00+00:00)
Despite both stocks lagging behind the broader market index, Seeking Alpha's Quant Rating system has approached them cautiously, assigning a Hold rating. In
contrast, Wall Street analysts express optimism, giving both stocks a Buy rating.

Given the prevailing market conditions and the upward trend in crude oil prices, analysts anticipate Y/Y growth in earnings per share and revenue for CVX, while
expecting a decline for XOM.

Also reporting: WisdomTree (WT), AbbVie (NYSE:ABBV), Phillips 66 (PSX), Colgate-Palmolive Company (CL), Sanofi (SNY), T. Rowe Price Group (TROW), Stanley Black
& Decker (SWK), Charter Communications (CHTR), Newell Brands (NWL), Xcel Energy (XEL), Aon (AON), AutoNation (AN), CBRE Group (CBRE), and more.

Related stock stories:
</item 130>

<item 131>
The people who ruined the internet (The Verge, 2023-11-01T13:00:00+00:00)
You can’t just be the most powerful observer in the world for two decades and not deeply warp what you are looking at.

For the past 25 years, the internet as we know it has been almost entirely defined and controlled by Google. What the SEOs do matters for all of us on a daily
basis, distorting how we perceive the world in ways we can hardly begin to imagine or understand. Yet any money that any SEO has made is a fraction of a crumb
compared to Google’s 10-layer cake. The company brings in hundreds of billions of dollars a year, profits that skew Google’s choices and priorities. As Google’s
founders wrote back in 1997: “we expect that advertising funded search engines will be inherently biased towards the advertisers and away from the needs of the
consumers.”

At the end of the day, it’s Google’s world, and the SEOs are only living in it

There’s a reason why most countries around the world have libraries that are public institutions: information that is controlled by a private business will
always be subject to that business’s bottom line.
</item 131>

<item 132>
Earnings week ahead: DocuSign, NIO, Broadcom, GameStop and more (Seeking Alpha, 2023-12-03T13:02:00+00:00)
(GTLB) is due to post its Q3 results after the market closes on Monday. With a 10% surge in the stock this year, Seeking Alpha's Quant Rating system suggests a
Hold, expressing concerns about valuation. This contrasts with Wall Street analysts, who advocate a Buy rating.

Recently, Raymond James has rated the stock with a Market Perform rating, citing potential market exuberance and growth potential in fiscal 2025 due to a large
total addressable market, healthy customers, and a value proposition favoring consolidation over fragmentation.

On the other hand, Cantor Fitzgerald started coverage with an Overweight rating and a $55 price target, as the company anticipates benefits from product
consolidation and the generative artificial intelligence wave.

Consensus EPS Estimates: -$0.01

Consensus Revenue Estimates: $141.04M

Earnings Insight: GitLab has beaten EPS and revenue expectations in 8 straight quarters.
</item 132>

<item 133>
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
</item 133>

<item 134>
The small and affordable EVs we lost in 2023 (TechCrunch, 2023-12-19T15:08:55+00:00)
Several would-be antidotes to the supersized and high-priced EV trend kicked the bucket this year. That’s bad news for everyone, even if you’d pick a beefy
Cybertruck over something resembling a teeny Kei car.

Cars in general are no substitute for more efficient modes of transportation, including trains and bikes. But the last thing the climate and most budgets need
is another tank-like truck or SUV. Large, heavy electric vehicles demand more materials and energy than smaller EVs; that means more avoidable greenhouse gas
emissions during and after production. Despite these downsides, automakers build big because big sells.

Numerous vehicles from startups and some legacy automakers challenge the “bigger is better” notion via compact designs and smaller price tags. Yet, little
typically comes of their resistance. We observed as much with several ill-fated EVs this year, including the ElectraMeccanica Solo, Sono Sion and Mazda MX-30.
</item 134>

<item 135>
Patterns of Surface Warming Matter for Climate Sensitivity (Eos: Earth And Space Science News, 2023-10-31T12:03:09+00:00)
The other end of the uncertainty range implies that the pattern effect might have been negligible over the past century and that it might apply only over
shorter timescales or in drastically different climate states.

Difficulty in quantifying the pattern effect stems from uncertainties in observed surface temperature trends, the magnitude of ocean heat uptake, and the short
observational record of Earth’s energy budget. Our incomplete quantitative understanding of how clouds react to their environment and how these dependences are
represented in the highly parameterized climate models further limits our ability to quantify the full range of the possible and recently realized pattern
effect.

Pressing, fundamental questions for climate dynamics concern how surface temperature patterns come about, how Earth’s radiation budget depends on the details of
the surface temperature patterns, and the extent to which the two depend on each other.
</item 135>

<item 136>
Here’s how Rainforest, a budding Stripe rival, aims to win over software companies (TechCrunch, 2023-10-08T14:16:01+00:00)
Read more. — Christine

Weekly News

Banking-as-a-service startup Synapse confirmed Friday that it laid off 86 people, or about 40% of the company. The San Francisco–based company, which operates a
platform enabling banks and fintech companies to easily develop financial services, has been open about past layoffs. In June, CEO Sankaet Pathak wrote in a
blog post that the company had let go of 18% of its workforce as “the current macroeconomic conditions” had begun to impact its clients and platforms, affecting
its anticipated growth. More here.

Visa plans to invest $100 million in companies developing generative AI technologies and applications “that will impact the future of commerce and payments,”
Mary Ann reports. Visa Ventures head David Roff told TechCrunch that the fintech giant has “a lot of flexibility” with regards to how many investments it would
make out of the new fund, and average check size. More here.
</item 136>

<item 137>
The people who ruined the internet (The Verge, 2023-11-01T13:00:00+00:00)
The links that pop up when they go looking for answers online, they say, are “absolutely unusable”; “garbage”; and “a nightmare” because “a lot of the content
doesn’t feel authentic.” Some blame Google itself, asserting that an all-powerful, all-seeing, trillion-dollar corporation with a 90 percent market share for
online search is corrupting our access to the truth. But others blame the people I wanted to see in Florida, the ones who engage in the mysterious art of search
engine optimization, or SEO.

Doing SEO is less straightforward than buying the advertising space labeled “Sponsored” above organic search results; it’s more like the Wizard of Oz projecting
his voice to magnify his authority. The goal is to tell the algorithm whatever it needs to hear for a site to appear as high up as possible in search results,
leveraging Google’s supposed objectivity to lure people in and then, usually, show them some kind of advertising. Voilà: a business model!
</item 137>

<item 138>
Check Point sees 'fantastic' year ahead even as rival report disappointing billings (Seeking Alpha, 2023-11-18T13:56:00+00:00)
Unfortunately, it’s because there are more hacks out there than ever before.”

Financials

Sales at Check Point (CHKP) have grown on a yearly basis amid the increase in demand. For the most recently reported quarter, non-GAAP earnings of $2.07 per
share beat the average analyst estimate by 5 cents, while revenue of $596.3M beat by $3.78M.

That resulted in an upgrade late last month at Piper Sandler with signs of recovery on the horizon.

The demand for cybersecurity is strong, but companies are not immune to the realities of the global economy.

This week, rival Palo Alto Networks (NASDAQ:PANW) lowered its billings forecast for the fiscal year, citing the cost of money which has remained a constant
discussion with and focus for customers.

It said it is constantly discussing payments in its annual billings plans, which can create variability on total billings more than before depending on
financing used or the duration of contracts.
</item 138>

<item 139>
Digital twin market: Analyzing growth and 4 emerging trends (Iot Business News, 2023-11-18T16:01:30+00:00)
The partnership addressed similar challenges related to Industry 4.0 and Smart Manufacturing.

DTC digital twin interoperability framework

The Digital Twin Consortium (DTC), a collaborative partnership of industry, academia, and government experts, released the Digital Twin System Interoperability
Framework to “unify a nascent ecosystem of high-value, multi-vendor services that can seamlessly ‘plug into’ a multi-dimensional, interoperable system of
systems.”

DTC and IDTA collaboration

DTC and the Industrial Digital Twin Association (IDTA) announced a liaison agreement to collaborate on standardization requirements, enabling interoperability
through discussions, aligning work in horizontal domains, and collaborating on open-source projects, contributions, and reference implementations.

DTC and OPC Foundation collaboration

DTC and the OPC Foundation announced a liaison agreement to “accelerate the development and adoption of digital twin-enabling technologies,” promoting
interoperability standards and processes to advance the use of digital twins in manufacturing across multiple industries.
</item 139>

<item 140>
Reliance Industries: With the stock having underperformed Nifty 50 in last three years, is it time to buy? (Business Line, 2023-12-09T13:15:42+00:00)
With the stock still leaving some money on the table at current levels, long-term investors can accumulate it on dips for four reasons — one, reasonable
valuations; two, being at pole position in India’s high-growth digital and retail business; three, potential for large-scale value creation, similar to its
digital and retail forays, in the renewable energy space (not reflected in current valuations); four, stable O2C business.

Growth engines

The launch of Jio’s data services in 2016, maturation of the retail business and subsequent stake sales in FY21 were the key catalysts that drove the stock’s
outperformance in the last six years. Although there has already been a significant re-rating in valuation the markets have assigned to both businesses, scope
for further outperformance from these businesses remains, given the opportunity ahead.
</item 140>

<item 141>
Alexis Ohanian says he’s a ‘techno optimist,’ despite social media’s impact on society (TechCrunch, 2023-10-31T17:21:47+00:00)
Despite the problems with social media and the urgency, in terms of its impact on society, Ohanian believes there’s still some hope. He noted, for example, that
the founders his fund 776 invests in are much smarter and more aware of the issues than he ever was at their age. Perhaps the next platforms will still be
addictive, but in a way that doesn’t “further disrupt democracy,” he mused.

He also believes that after everything on social media becomes so perfectly curated for us, our brains will start to crave things that are not. “I think we’ll
see a rebirth of live gatherings and in-person experiences…the bright side of this is that I hope it then gets us back in touch with our humanity, and the
things that no amount of AI can replace.”

“I want to be an optimist about it,” Ohanian added. “And I think there’s still a path forward but we’re fighting against very, very strong human things.
</item 141>

<item 142>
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
</item 142>

<item 143>
The people who ruined the internet (The Verge, 2023-11-01T13:00:00+00:00)
“There are a lot of scammers in every single business. It’s just easier to call yourself an SEO than a doctor,” said Barry Schwartz. Schwartz is an unbelievably
fast talker and a prolific writer who has spent the past two decades covering SEO for the trade rag Search Engine Land. Both over the phone with me and in his
work, he has defended SEO as a legitimate, dignified pursuit: “The search community is filled with hard-working individuals working to help their clients’
websites succeed in Google Search. That success is not done through dark, corrupt or shady tactics but rather hard, smart and thorough work.”

Several people that I spoke to made a similar point: the best SEOs are the ones that follow Google’s rules, which essentially ask you to make amazing websites
without even thinking about Google. You are not supposed to make any attempt to artificially boost a website’s ranking; you are supposed to be designing
websites for human readers, not for the algorithm.
</item 143>

<item 144>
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
</item 144>

<item 145>
Earnings week ahead: DocuSign, NIO, Broadcom, GameStop and more (Seeking Alpha, 2023-12-03T13:02:00+00:00)
Also reporting: Science Applications International Corporation (SAIC), Fusion Fuel Green PLC (HTOO), IDT Corporation (IDT), JOANN (JOAN), RGC Resources(RGCO),
and more.

Tuesday, December 5

NIO (NIO)

NIO (NIO) is all set to release its Q3 earnings before the bell on Tuesday. The Wall Street consensus remains at Buy, while Seeking Alpha’s Quant Ratings
maintain a Hold rating on the stock due to concerns about profitability and valuation.

On Friday, the EV maker announced that deliveries rose 12.6% Y/Y but dipped roughly 1% M/M to 15,959 vehicles in November.

Stone Fox Capital, an SA Investing Group leader, notes that NIO's stock has fallen below $8, attributing the move to fluctuating monthly delivery numbers and
inconsistent EV deliveries. Despite achieving an electric vehicle delivery record in Q3, the recent 10% workforce reduction raises concerns for Q4, Stone Fox
Capital noted.
</item 145>

<item 146>
Alexis Ohanian says he’s a ‘techno optimist,’ despite social media’s impact on society (TechCrunch, 2023-10-31T17:21:47+00:00)
And if we can solve it, it will do so much good. It really, really will because we will find out we have more in common than not,” he said.
</item 146>

<item 147>
Nobel Prize winner shocked by early morning phone call from Sweden: 'It was ringing during the night, but I didn’t answer it because I’m trying to get some
sleep, basically' (Fortune, 2023-10-04T21:15:43+00:00)
But it wasn’t until several decades later that scientists could manufacture quantum dots in a lab.

In the 1980s, Ekimov, 78, and Brus, 80, honed the theory and developed early laboratory techniques for creating particles that emit varying colors by adjusting
sizes. In 1993, Bawendi, 62, developed new chemical methods for producing the particles quickly and uniformly — which soon enabled a variety of scalable
commercial applications, including in electronics displays.

Judy Giordan, president of the American Chemical Society, said she was thrilled at this year’s winners.

“What we care about a lot in chemistry is being able to make and tailor novel structures and architectures to solve problems that help people and the planet,”
Giordan said.
</item 147>

<item 148>
Creation of quantum dots wins 2023 chemistry Nobel (Science News For Students, 2023-10-04T21:11:57+00:00)
This opened up a world of possible uses for the dots.

For one thing, quantum dots can be used to subtly change the color of LED lights. This can dramatically improve the lights’ energy efficiency.

Quantum dots are also useful in medicine. They can be injected into the body and attached to cells from the body’s immune system. Such cells swarm cancerous
tissues. By tagging the cells with fluorescent quantum dots, surgeons can spot even hard-to-see tumors inside the body.

Quantum dots can also be tuned to absorb different colors of light. So they could be used to build solar panels that soak up sunlight well in different
conditions. The dots may even be used to build quantum computers. Such computers promise to run much faster than any normal computer ever could.

This year’s chemistry Nobel is well-deserved, says Warren Chan. He’s a biomedical engineer and chemist at the University of Toronto in Canada. “They’re the ones
who built the foundation,” Chan says of the winners.
</item 148>

<item 149>
Bringing aqueous rechargeable zinc iodine batteries to the mainstream energy market (Advanced Science News, 2023-09-26T11:50:40+00:00)
“The adhesion between the polyanionic and polycationic hydrogel components is remarkably robust, effectively mitigating the swelling of the hydrogel even in the
absence of a cellulose paper scaffold,” Fan explained. “The unexpectedly strong iodine adsorption capability of the positively charged hydrogel has led to a
striking and rapid color transformation, exceeding our initial expectations.

Despite promising results, Fan acknowledged there is much to do before the battery can be brought to the mass market.

“We have to note that in terms of mass or volume energy density, so far, the ZIB is still far from the commercial lithium-ion batteries,” Fan conceded. “The
hydrogel electrolytes need to be further improved in terms of ion conductivity and stability. In addition, hydrogel electrolytes should be compatible with other
battery components, including electrodes and separators.”

The researcher also pointed out that large-scale and cost-effective production methods for hydrogel electrolytes are a prerequisite before the aqueous zinc
iodine batteries is ready for widescale commercial use.
</item 149>

<item 150>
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
</item 150>

<item 151>
Here’s how Rainforest, a budding Stripe rival, aims to win over software companies (TechCrunch, 2023-10-08T14:16:01+00:00)
Welcome back to The Interchange, where we take a look at the hottest fintech news of the previous week. If you want to receive The Interchange directly in your
inbox every Sunday, head here to sign up! After a bit of a quiet period, things in the world of fintech picked up in a big way this past week. We wrote about
some notable fundraises, how PayPal was hit with an antitrust lawsuit, how Bolt is trying to move on after an SEC probe, and much more.

Rainforest takes on the bigger players

It’s not every day that we’re pitched companies that feel like they are taking on bigger players in a really meaningful way. This past week, I wrote about
Rainforest, an Atlanta-based startup that is taking on incumbents such as Fiserv and FIS, as well as trying to take market share from other fintechs such as
Stripe with its offering. Rainforest works with software companies to help them embed financial services and payments into their platforms.
</item 151>

<item 152>
The people who ruined the internet (The Verge, 2023-11-01T13:00:00+00:00)
Ray reassured me that I was not crazy. Google results today do feel different from how they felt just five or six years ago for two major reasons. The first was
Google’s response to the disinformation panic around the 2016 election, which involved questioning the notion that the most reliable information could be chosen
by a form of popularity, meaning how many links a site received from other sites. As a result, the algorithm seemed to change its approach to links, especially
when it came to news and sites offering legal, financial, or health advice, and instead paid more attention to what Google came to call E-E-A-T: experience,
expertise, authoritativeness, and trustworthiness.

“E-E-A-T has had a pretty big impact on what types of results you see,” Ray told me. She’s done extensive (and fascinating) research around how certain sites
have fared under these new guidelines: Urban Dictionary, down! Mayo Clinic, up! Some people consider EEAT part of what’s making results better than ever.
</item 152>

<item 153>
CEO David Baszucki’s mission to make Roblox a billion-player platform (The Verge, 2023-10-12T14:01:00+00:00)
It’s just impossible to have that much content. So that content needs to come to the device in a very unique architecture where there’s very low latency,
there’s a lot of local 3D simulation, but at the same time, on the cloud, that content needs to load and connect very fast. And I think this architectural
inevitability of a 3D connection platform where we can go everywhere instantly is maybe what you’re thinking about or referring to. I would say, Apple, these
platforms, are very aware of this inevitable architecture for 3D and are actually very big supporters of it.

Andrew Melnizek: Hey. Andrew with The Verge. Last week, we saw some leaked internal emails from Microsoft’s Xbox CEO Phil Spencer, and he talked about the
future of AAA game publishing and development. It’s just really expensive. People have to take bigger bets to succeed, and it’s getting harder and harder.
</item 153>

<item 154>
If your startup doesn’t seem impossible at first, it’s not hard enough (TechCrunch, 2023-11-03T19:05:30+00:00)
The latest funding round brings QI Tech’s total capital raised to $262 million.

New Web Summit CEO appointed: Former Wikimedia Foundation CEO Katherine Maher has been appointed as the new CEO of Web Summit, following the controversial
departure of its previous leader, Paddy Cosgrave. Maher’s appointment comes as the tech conference faces a challenge to rebuild relationships and trust within
the tech community.

Top reads on TechCrunch this week

Shinier, smarter maps: Google is rolling out a variety of updates for Maps, incorporating AI technology to enhance user experience. The feature is currently
available in France, Germany, Japan, the U.K. and the U.S., with plans for further expansion.

From stop-and-start to charging ahead: Over on TC+, Tim has had it with U.S. automakers hesitating on EVs, as Ford and GM are showing signs of backing away from
their commitment to electric vehicles. Cowards.
</item 154>

<item 155>
Is Google Search better than the rest? And is that fair? (The Age, 2023-10-22T18:00:00+00:00)
The question remains, why do users prefer Google? And if the answer, as Walker says, is that Google is simply better, the question becomes whether that’s down
to its scale, its longevity, its ubiquity and all the user data it sucks up, which no other company could possibly match.

For the US, which has to prove that Google somehow broke the law to achieve the status quo, this legal case could be an uphill battle. But for the rest of us,
it offers a rare opportunity for some insight into what the tech giant does with its enormous market share. Is it still focused on being the best? Or, as has
been alleged, does it use its ubiquity to squeeze us for money even at the expense of product quality? How ‘organic’ are Google’s results? This month, Wired
posted an opinion article by lawyer and privacy advocate Megan Gray, which alleged that Google had accidentally revealed during the trial that it manipulates
people’s search queries for maximum ad revenue.
</item 155>

<item 156>
The Ray-Ban Meta smart glasses actually make the future look cool (The Verge, 2023-10-20T14:00:00+00:00)
A co-worker told me they bought a pair of these glasses partly because if someone tries to murder them while walking the dog, they can grab footage of their
potential assailant.

I have no real answers here. If everyone had a pair of these tomorrow, would I start to treat people wearing Wayfarers differently? A part of me wishes that I’d
be the wary privacy stalwart. But the depressing reality is I already live like everything in my life is surveilled. What do a few hundred extra smart glasses
cameras matter?

A turning point

I’ll say it again. Meta isn’t reinventing smart glasses. What it’s done is nail the execution. Culturally, I also think the timing is ripe. We’re more
desensitized than ever to surveillance, and a lot of us are trying to look less at phone screens. If smartwatches can field notifications, then maybe smart
glasses can replace the camera and take calls in scenarios where phones aren’t ideal.
</item 156>

<item 157>
Tires are saving us — and killing us, too (The Verge, 2023-11-17T13:45:00+00:00)
Chief among them? Location: “Hevea trees are primarily grown in Southeast Asia,” he says, “while guayule is grown in the Southwestern US.”

This is also a climate resiliency play. Guayule provides an alternate drought-resistant source for natural rubber at a time when global temperature patterns are
behaving like the stock market: highly unpredictable but trending upward.

Virtually every tire manufacturer is making at least token efforts to increase the usage of sustainable materials like guayule. Yokohama is using motorsports to
develop its Advan A005 tire, which debuted at last year’s Pikes Peak International Hill Climb and contains 33 percent sustainable materials, including
biomass-derived rubber. Michelin, meanwhile, shod Porsche’s prototype electric GT4 e-Performance racer with tires said to be 53 percent renewable, like strap
steel and lemon peels.

That all may sound like marketing plays — and it partly is — but motorsports have historically proven an ideal development opportunity in the automotive
industry.
</item 157>

<item 158>
Alexis Ohanian says he’s a ‘techno optimist,’ despite social media’s impact on society (TechCrunch, 2023-10-31T17:21:47+00:00)
Though he’s glad that access to the technology has broadened, that has come with many complications.

“I don’t like the idea that the internet I’m so nostalgic for was actually an ivory tower,” he said, but on the flip side, he said, we’re all exposed to more
people, in real-time, than we could have ever fathomed. And that can put people at odds with one another and with everyone’s different versions of the truth —
even if their truth is believing in something as far-fetched as the earth being flat, he said, pointing to one example that has a following on Reddit.

Meanwhile, asking platforms like Facebook, Twitter, or Reddit to be in charge of verifying truth and accuracy is a difficult task, he said. Ohanian also called
out TikTok as “an arm for the Chinese government” that’s really good at “feeding us what we want, when we want it” — in other words, not always a fountain of
truth, either.
</item 158>

<item 159>
Tesla ‘digs its own grave with the Cybertruck,’ Convoy collapses and Rivian scores a win at Rebelle (TechCrunch, 2023-10-22T19:15:29+00:00)
Other deals that got our attention . . .

Hayden AI, an AI and geospatial analytics company, raised $53 million in a Series B funding round led by the Drawdown Fund. The company’s tech is being used by
government agencies to enforce traffic violations that obstruct transit buses and capture data to help increase ridership and improve traffic efficiency.

Commercial fleet insurance startup Nirvana Insurance has raised a $57 million Series B to expand its big data platform, hire new staff and grow its business in
the trucking industry. Lightspeed Venture Partners led the round, with General Catalyst and Valor Equity Partners also participating. The round doubles
Nirvana’s valuation to more than $350 million post-money.

Supply chain logistics company Transfix raised a $40 million Series F. The company is backed by New Enterprise Associates, G Squared and Canvas Ventures.

EV charging company Wallbox has acquired the operations and assets of German-based EV charging solutions company ABL for €15 million.
</item 159>

<item 160>
X plans to use payment, phone and ID verification to stop bots, in addition to the new $1/yr fee (TechCrunch, 2023-10-18T17:33:48+00:00)
A report this week from market intelligence firm Similarweb, for example, found that X’s web traffic and monthly active users on mobile had declined
post-acquisition.

Users today have far more options for microblogging and public discourse, thanks to products from Twitter-like startups and tech companies such as Spill,
Bluesky, Pebble, Countersocial, Spoutible, Hive and the open source platform Mastodon, as well as efforts from tech giants, like Meta’s new app Threads. Few of
the other social apps currently charge a fee, unless it’s for premium features, like some of the third-party Mastodon apps do.

In addition to presenting friction at sign-up, other critics have argued a fee could exclude genuine users and increase the digital divide.
</item 160>

<item 161>
Strategizing for sustainable development (Business World, 2023-11-05T11:26:10+00:00)
Noel P. Rabaja the strategy and transactions (SaT) service leader of SGV & Co.
</item 161>

<item 162>
Reliance Industries: With the stock having underperformed Nifty 50 in last three years, is it time to buy? (Business Line, 2023-12-09T13:15:42+00:00)
Adjusted for debt, its valuation is around $200 billion, which matches its current market cap. Adding value of E&P, and high potential for large-scale value
creation from green energy business, there is some money left on the table for long-term investors who can accumulate the stock on dips.

At a time when small and mid-cap stock valuations are trading at dizzying valuations, large caps like RIL may be safer bets for the long term.

Why Growth engines intact Valuation reasonable Potential value of green energy business not reflected
</item 162>

<item 163>
Reliance Industries: With the stock having underperformed Nifty 50 in last three years, is it time to buy? (Business Line, 2023-12-09T13:15:42+00:00)
While how exactly things will pan out in the Indian retail industry is out in the open, this can provide a perspective on the potential growth for Reliance
Retail.

In recent years, Reliance Retail business has witnessed solid growth with FY21-23 revenue and EBITDA CAGR of 38 and 50 per cent respectively fuelled by a
combination of store additions, acquisitions (totalling to $1.2 billion) and its phygital model with acquisitions such as Netmeds, Clovia being digital brands.
Besides apparel, grocery and electronics, the company, through acquisitions, has gained foothold in newer segments such as pharmacy (Netmeds), fashion (Zivame,
Clovia) and D2C (Urban ladder), which will drive growth in the medium term.

With dominance in digital and retail ecosystem and scope to enhance synergies across these, Reliance is strategically positioned to garner a good share of the
consumer spending which will happen over the next decades with its consumer facing businesses.
</item 163>

<item 164>
The world came tantalizingly close to a deal to phase out fossil fuels (The Verge, 2023-12-13T07:27:19+00:00)
Clean energy on the rise

Even though the lack of a clear plan to phase out fossil fuels is a blow to climate action, this isn’t exactly a zero sum game. Solar and wind power are already
cheaper alternatives to coal, oil, and gas in most of the world when it comes to meeting new electricity demand. Nearly all of the world’s new electricity
supply over the next few years is expected to come from renewable and nuclear energy, according to the International Energy Agency. The agency, which was
initially founded to safeguard the world’s fuel supply after the 1970s oil crisis, called a global transition to clean energy “unstoppable” earlier this year
and forecast that demand for coal, oil, and gas would peak this decade.

When it comes down to it, getting cleaner sources of energy online looks inevitable at this point. There were some notable new commitments on the clean energy
front in the final texts coming out of COP28, too.
</item 164>

<item 165>
What about the Mediterranean lifestyle reduces mortality? Scientists find out (Advanced Science News, 2023-09-26T09:49:27+00:00)
DOI: 10.1016/j.mayocp.2023.05.031

Feature image credit: Brooke Lark on Unsplash
</item 165>

<item 166>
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
</item 166>

<item 167>
Cruise hits the brakes on driverless, UAW makes progress and more EV backpedaling (TechCrunch, 2023-10-30T10:15:24+00:00)
Either way, Cruise said it’s now going to examine “processes, systems, and tools and reflect on how we can better operate in a way that will earn public trust.”

That might be a hefty challenge, especially in California. As the Cruise drama unfolded, opposition against robotaxis grew in cities like Los Angeles. And two
of the biggest groups to oppose robotaxi expansion in California are now formally working together.

Want to reach out with a tip, comment or complaint? Email Kirsten at kirsten.korosec@techcrunch.com or Rebecca at rebecca.techcrunch@gmail.com.

Reminder that you can drop us a note at tips@techcrunch.com. If you prefer to remain anonymous, click here to contact us, which includes SecureDrop
(instructions here) and various encrypted messaging apps.

Micromobbin’

Taiwanese battery swapping giant Gogoro came to play at the Japan Mobility Show 2023, showing off how its scooter batteries can also be used to power a tiny
car.
</item 167>

<item 168>
The Apple Watch’s double tap gesture points at a new way to use wearables (The Verge, 2023-10-25T17:04:01+00:00)
I find myself reaching for it much less — or when I do, it’s for much more intentional purposes like reading, shopping, or watching a video. The past few weeks
with double tap have felt like a glimpse into a smartwatch future that’s independent of phones — devices that, instead of triaging notifications and calls,
handle them entirely.
</item 168>

<item 169>
Here’s how Rainforest, a budding Stripe rival, aims to win over software companies (TechCrunch, 2023-10-08T14:16:01+00:00)
PayPal’s fees are, however, driven by the costs imposed upon them by the dominant card schemes, Visa, Mastercard and American Express. So, we can expect PayPal
will respond to this suit by arguing that it is as much of a price taker as the merchants themselves, and that the terms imposed upon it by the card schemes
drive some of its anti-steering rules.”

PayPal did not respond to requests for comment. — Mary Ann

Bolt CEO gets frank about SEC probe

Bolt Financial CEO Maju Kuruvilla told me in an interview that the one-click checkout company is putting a recent U.S. Securities and Exchange Commission probe
behind it and is moving on.

“It obviously is a very, very involved process, but we’re really happy to put that behind us,” Kuruvilla told TechCrunch.
</item 169>

<item 170>
Digital twin market: Analyzing growth and 4 emerging trends (Iot Business News, 2023-11-18T16:01:30+00:00)
Trend 4: Initiatives promoting interoperability of digital twins across systems from different vendors

Agreement on integration standards among the various digital twin technology providers is crucial for building cross-system digital twins. With standards,
manufacturers can offer services that can be applied to unique situations with other digital twin technology and software.

Recognizing this, countries and industry organizations have taken several steps to address this need:

Plattform Industrie 4.0 and CESMII

Plattform Industrie 4.0 and the Clean Energy Smart Manufacturing Innovation Institute (CESMII) partnered to establish standards for manufacturers in Germany and
the United States to better enable smart, sustainable competition. The partnership addressed similar challenges related to Industry 4.0 and Smart Manufacturing.
</item 170>

<item 171>
Founders, are events useful? (TechCrunch, 2023-10-13T19:05:37+00:00)
Google is now making it the default sign-in method for all users.

2 sec, let me text you some cash: When questioned about Mastercard’s prospects in emerging markets such as India, Mastercard’s CFO Sachin Mehra praised UPI for
helping with digitization but voiced reservations about its commercial sustainability, saying it is an “incredibly painful experience” for ecosystem
participants.

Bravely browsing — or searching — for a new job . . . : Brave Software, the maker of Brave Browser and Search, confirmed that it has laid off 9% of its
workforce across departments.
</item 171>

<item 172>
Teenage Engineering's K.O. II sampler proves the company can do cost-friendly cool (Engadget, 2023-12-19T15:00:38+00:00)
I used extra caution, along with some needle-nosed tweezers to support the fader as I applied its cap and so far… so good?

Photo by James Trew / Engadget

The K.O. II name tells us that Teenage Engineering considers this something of a sequel to the original PO-33 K.O. Clearly the K.O. II isn’t a Pocket Operator,
but its retro desk calculator aesthetic does take subtle design cues from that series. At 12-inches diagonally, it’s in iPad territory size-wise. The K.O. II
also runs on AAA batteries (or USB power) which is another nod to the PO series. It’s hard to say how long it’ll run on those batteries and it’ll vary from
brand to brand, but I’ve been using some cheap rechargeables for over a week and they seem to be going strong.

Personally, I was never particularly enamored with the Pocket Operators and much prefer the form factor of the K.O. II.
</item 172>

<item 173>
Alexis Ohanian says he’s a ‘techno optimist,’ despite social media’s impact on society (TechCrunch, 2023-10-31T17:21:47+00:00)
Does Reddit co-founder Alexis Ohanian have regrets over his creation? The entrepreneur and founder of venture fund Seven Seven Six, speaking at an event at the
University of Virginia, espoused a fairly negative view of the current social media landscape and the creator economy — an environment where he says, everyone
has “been so trained and conditioned now to just get the likes and retweets, get the upvotes…I wish I could be more optimistic about it, but we’re seeing it
play out before our eyes.” Still, he ultimately described himself as a “techno-optimist” — an apparent nod to a16z General Partner Marc Andreessen’s recent
diatribe where he claimed technology could solve all our problems.

“Guilty as charged,” Ohanian said, during his interview with Kara Swisher. “I do think that pendulum will swing back. I think even swifter than we realize.”
</item 173>

<item 174>
Digital twin market: Analyzing growth and 4 emerging trends (Iot Business News, 2023-11-18T16:01:30+00:00)
Digital twin market trends

We will now look at four trends helping digital twin market growth.

Trend 1: Digital twins deployed to meet sustainability goals

Sustainability was discussed in approximately 21% of recent CEO earnings calls and has remained a consistent topic throughout 2023. This pairs with our report’s
analysis that the pursuit of sustainability goals is a tailwind macro factor for the digital twin market.

To achieve their sustainability goals, many companies are exploring digital twins. Due to their ability to simulate real-world conditions and deliver real-time
information, organizations can optimize resource usage, reducing carbon emissions and improving supply and transportation networks.

According to Capgemini Research Institute’s 2022 digital twins report, 57% of organizations agreed that one of the key drivers for their digital twin
investments was improving their sustainability, and 51% agreed that digital twins would help achieve their organization’s environmental sustainability goals.

In our report, a former VP at an industrial automation vendor shared, “Digital solutions provide the visibility, analysis, and insight needed to address the
challenges inherent in sustainability goals.
</item 174>

<item 175>
Dangerous 'superbugs' are a growing threat, and antibiotics can't stop their rise. What can? (Live Science: The Most Interesting Articles,
2023-10-01T11:00:46+00:00)
This cost might be a decrease in virulence or an increased vulnerability to antibiotics.

(Image credit: Graphic made by Olha Pohrebniak via Getty Images. Adapted by Live Science.)

To date, phage therapy has mostly been tested through a regulatory framework known as "compassionate use" in patients like the Brussels Airport bombing victim,
whose infections had no other treatment options. Phage therapy has shown success in these settings, and in a recent observational study of 100 patients who
received phages alongside antibiotics.

So far in clinical trials, though, phage therapy generally hasn't worked better than standard antibiotics or a placebo. Topline results from two recent trials
hint at the treatment's effectiveness in specific lung and foot infections, but the full results have yet to be released.

Success in future trials will be key to getting phages into the clinic, Turner said.
</item 175>

<item 176>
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
</item 176>

<item 177>
Hitting the Books: We are the frogs in the boiling pot, it's time we started governing like it. (Engadget, 2023-10-01T14:30:34+00:00)
Media theorist Geert Lovink reflects on a 1996 interview with John Perry Barlow, Electronic Frontier Foundation cofounder and Grateful Dead lyricist, in which
Barlow was describing how cyberspace was connecting each and every synapse of all citizens on the planet. As Lovink writes, “Apart from the so-called last
billion we’re there now. This is what we can all agree on. The corona crisis is the first Event in World History where the internet doesn’t merely play ‘a role’
— the Event coincides with the Net. There’s a deep irony to this. The virus and the network ... sigh, that’s an old trope, right?” Indeed, read through one
cultural history, it seems obvious that we would reach this point of being globally networked, and that the Internet would not just “play a role” in global
events like COVID-19 or climate change, but shape them.
</item 177>

<item 178>
Bringing aqueous rechargeable zinc iodine batteries to the mainstream energy market (Advanced Science News, 2023-09-26T11:50:40+00:00)
The polyiodides are immobilized at the cathode side of the battery, and reactions in which iodine is both stripped of electrons (oxidization) and also granted
electrons (reduction) — so-called “redox reactions” — are sped up thanks to the synchronized rapid transport of ions and electrons.

The solid nature of the hydrogel electrolyte can also limit the growth of dendrites thanks to its mechanical strength, which acts as a physical barrier not
present in liquid electrolytes.

Tentative first steps

Testing their aqueous hydrogel-modified zinc iodine batteries battery, the team found that the decay rate was ultralow, with the energy storage capacity of the
battery retained to an outstanding level over the course of 18,000 discharge and recharge cycles. This outstrips the stability of currently available zinc
iodine batteries, and their test battery also delivered some surprising results.
</item 178>

<item 179>
The people who ruined the internet (The Verge, 2023-11-01T13:00:00+00:00)
Kent has done his fair share of SEO jobs but also has something of an outsider’s perspective. For years, he’s been telling people that part of the SEO
industry’s reputation problem is that 80 percent of SEOs are scammers.

“A lot of companies and individuals out there selling their services as SEO gurus don’t know what they’re doing or don’t really give a damn,” he explained. As a
consultant, he’s often had businesses ask him to vet the work of other SEOs. “I would take a look at their site and determine the firm had done next to nothing
and had been charging thousands a month for years on end.”

When I ran this 80 percent scam figure by other SEOs, most agreed it sounded accurate, though people were divided about what to ascribe to greed and what was
just stupidity.

“It isn’t because they have a scammer’s heart,” said Bruce Clay. “It’s because they don’t have the real expertise.”
</item 179>

<item 180>
'We know far more about the deep ocean than the moon or Mars,' says explorer Jon Copley (Live Science: The Most Interesting Articles, 2023-09-28T11:01:16+00:00)
How worried are you about that?

JC: I think it's great that deep sea mining has made people care more about the deep ocean, but it hasn't actually started yet and research does not support
some of the more hyperbolic headlines.

Related: More than 5,000 new species found in 'pristine' deep-sea wilderness. But they could soon be wiped out.

There's a lot of research focused on how we're going to manage mining, if it does go ahead. And there are some habitat types in the deep ocean that we don't
need to do further research on, because we know they are so vulnerable. We know that we would risk species extinction at active hydrothermal vents, for example,
because they're a tiny habitat globally — just 50 square kilometers [19 square miles] — with more than 400 animal species not found in any other habitat type.
</item 180>

<item 181>
Cruise hits the brakes on driverless, UAW makes progress and more EV backpedaling (TechCrunch, 2023-10-30T10:15:24+00:00)
After all, that would require Gogoro to set up a swapping network in those regions. But if so, it would signal a new revenue stream for the company, which has
been struggling to reach profitability amid softening demand and large investments into international expansion.

— Rebecca Bellan

Deal of the week

Well this is a fun one.

Flexport is in talks to acquire the technology of Convoy, the once buzzy digital freight startup that abruptly shuttered after failing to find a buyer. This
possible deal, which was reported by WSJ, didn’t have any other details, but it still made me raise an eyebrow.

Lest you forget, Flexport founder Ryan Petersen just took back the CEO title after his hand-picked successor was pushed out. Petersen’s big message has been
getting the company’s financial house back in order and has criticized former CEO Dave Clark of overspending, specifically around hiring and expanding too
quickly.
</item 181>

<item 182>
The people who ruined the internet (The Verge, 2023-11-01T13:00:00+00:00)
Over the phone, Cutts came off as humble and thoughtful, acknowledging the nuances and challenges of the search engine business, while Sullivan sounded like an
impatient corporate stooge, trying to gaslight me into believing the sky was red.

But here’s the part where I started to feel the way I’ve felt so often in recent years, like I was losing my grip on reality: Sullivan was not the only person
who tried to tell me that search results have improved significantly. Out of the dozen-plus SEOs that I spoke with at length, nearly every single one insisted
that search results are way better than they used to be. And except for Sullivan, these were not people with an incentive to praise Google. If anything, these
were folks who lamented how much harder it had become for them to take advantage of Google. Today, they told me, search results are just objectively more
accurate. More useful. More difficult to manipulate.

This was not what I had been noticing, and this was certainly not what I had been hearing from friends and journalists and friends who are journalists.
</item 182>

<item 183>
Meltwater, the media monitoring startup, gets a $65M investment from Verdane (TechCrunch, 2023-12-18T10:54:31+00:00)
The deal underscores a couple of important themes in the world of European tech and VC.

The first of these is the fact that tech companies continue to see huge pressure on their valuations. Meltwater’s current market cap of just under $600 million
is actually less than the company raised over the years when it was a privately held startup (over $700 million, per PitchBook data), and less than half of its
valuation when it went public in December 2020 at over $1 billion.

The second is the nature of dealmaking at the moment and the efforts that investors are making to de-risk. The market is particularly tight at the moment in
Europe: VC firm Atomico’s annual deep dive into the funding landscape in Europe (which it puts together with a number of third-party research firms and
particpation from others in the ecosystem) found that funding in 2023 halved to just $43 billion, and private equity firms are making a much bigger appearance
in deals to make up some of the drop from VC.
</item 183>

<item 184>
Hitting the Books: We are the frogs in the boiling pot, it's time we started governing like it. (Engadget, 2023-10-01T14:30:34+00:00)
Right now, the current plot is about the centralization of discourse on a few corporate platforms. The rise of the platforms brings potential to network
democratic uprisings, as well as buoy authoritarian leaders through post-truth memes and algorithms optimized to dish out anger and hatred. This is a more
challenging story to narrate, because the setting is everywhere. The story unfolds in our bedrooms while we should be sleeping or waking up, filling the most
quotidian moments of waiting in line in the grocery store or while in transit. The characters are us, even more intimately than with climate change. It makes it
hard to see the shape and meaning of this story. And while we are increasingly aware of the influence that shifting our media and social lives onto big tech
platforms has on our democracy, less attention is devoted to the influence this has on our ability to respond to climate change.

Think about these three forces meeting — climate change, authoritarianism, the Internet. What comes to mind?
</item 184>

<item 185>
A provocative role for technologists in product innovation (TechCrunch, 2023-12-21T16:35:31+00:00)
Too often, design is minimized to only the act of making user interfaces pretty. Product design is much deeper and broader in scope than visual design assets.
For example, product design can give direction and focus to a business strategy, user experience strategy, or technology explorations.

The process establishes a guide rail throughout any innovation initiative. The core of product design is decision-making with an astute instinct for making the
best decisions at the most opportune time. Product design helps reduce risk and leads to more effective innovation through quality decision-making.

A progressive role for technologists

Technologists play a strategic role in product innovation and should bring a metaphysical perspective in addition to being punctilious. Our job is to
communicate the essence of a technology and think strategically about the application of technologies to problem spaces. We are most constructive when we
translate the technicals of “how to make X do Y” to “these are the types of products and services realizable with technology X.”
</item 185>

<item 186>
Tesla ‘digs its own grave with the Cybertruck,’ Convoy collapses and Rivian scores a win at Rebelle (TechCrunch, 2023-10-22T19:15:29+00:00)
The former Amazon and Google executive, who has a background in strategy and management consulting, told TechCrunch that when he was struck by the urge to start
a company, he researched the money-attracting industries of the world, and then, using AngelList, saw how many companies were trying to disrupt those
industries.

Here’s the nugget:

His search yielded thousands of companies that were working on industries ranging from telecommunications and fashion to video games and food. Billions of
dollars were going into trucking each year but fewer than 30 startups showed an interest in the field.

“I saw a massive opportunity and few people going after it,” Lewis told TechCrunch.

And then later, when asked if his method of deciding on a direction for a startup is still a good method, Lewis said, in short, yes. Read the whole interview
from May 2022 here.

Other deals that got our attention . . .
</item 186>

<item 187>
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
</item 187>

<item 188>
Consistent policy is key to unlocking the climate tech boom, but the UK’s U-turn isn’t helping (TechCrunch, 2023-10-13T17:00:20+00:00)
People will lose jobs. And action, alas, will be further delayed.

In the end, it’s simple: Inconsistency breeds uncertainty. So give us consistency. It is possible for our sector to succeed in spite of bad policies. But to
thrive, we need consistent resolutions and behavior from a government that actually cares about leading in this critical fight. Given the colossal stakes, which
were at least recently taken seriously, is that really asking too much?
</item 188>

<item 189>
Bringing aqueous rechargeable zinc iodine batteries to the mainstream energy market (Advanced Science News, 2023-09-26T11:50:40+00:00)
New research aims to improve the stability and safety of alternatives to rechargeable lithium-ion batteries using aqueous zinc and hydrogels.

The demand for rechargeable batteries as a result of the growth of both the personal electronics and electric vehicle markets has grown steadily over the last
decade. Lithium-ion batteries are one of the technologies that have emerged and matured due to this demand.

In 2020, Statista estimated that lithium-ion batteries accounted for 185 gigawatts (GWh) of energy consumed, and this energy demand is projected to reach 2,035
GWh by 2030. Most of this growth is accounted for by the increased desire for electric vehicles as people turn away from fossil fuels.

While it is undeniable that lithium-ion batteries are more environmentally friendly than fossil fuels and while they are also relatively inexpensive, these
batteries aren’t perfect.
</item 189>

<item 190>
The best apps and tools for managing your money online (The Verge, 2023-11-12T13:00:00+00:00)
It has a lot of potential in its ability, and you get to keep discovering features as it learns about your preferences.” – Rich

“I have recently gotten into the 60 Songs That Explain the ‘90s podcast. I am definitely not an early adopter here but am loving the deep dives on the songs
paired with just the right amount of sarcasm and history.” – Antek

“I’m pumped for the finale of Scavengers Reign! Really enjoyed the season with fantastic planet symbiotic flora, Aeon Flux adult animation / themes, and not
everyone is making it out alive.” – BG

“For over 15 years I have made a regular pilgrimage to Kriegs.net to check out the wallpaper that he puts out consistently by the start of the month. The design
is usually themed to the season and comes with the option of a calendar in the image. I don’t know if this is a widely known resource, but it has always felt
like a little secret that only I know about, which I am now willing to share.”
</item 190>

<item 191>
A scientist reckons with climate grief (Yahoo News, 2023-12-24T13:06:02+00:00)
Kalmus, trailed by a reporter, buzzed around the homestead like a giddy kid, hiking back and forth to a home in an eco-village near the Possibility Alliance
where he was living and working on his research. He tramped down a forest trail in bare feet, paused work for a midday dip in a shady stream and never changed
his T-shirt.

He ground his coffee with a mortar and pestle, thumbed through a book of Enneagram personality types on the porch with his son Zane and listened to Ethan’s
stories about sailing across the Atlantic in a cargo ship to avoid the carbon emissions of flying.

“I feel met by Peter,” Sarah Wilcox-Hughes said of Kalmus. “I don’t feel like there are many people prioritizing the needs of the planet as he is and we are.”

Kalmus found life in Belfast, and at the Possibility Alliance, slower, richer and more connected to the natural world.
</item 191>

<item 192>
Bringing aqueous rechargeable zinc iodine batteries to the mainstream energy market (Advanced Science News, 2023-09-26T11:50:40+00:00)
In a new paper published in the journal Advanced Materials, Nanyang Technological University (NTU), School of Physical and Mathematical Sciences professor
Hongjin Fan and his co-authors examine different electrolytes for aqueous zinc ion batteries that take the form of hydrogels — three-dimensional network
structures that are capable of storing large amounts of water — to address some of these challenges.

“The core concept of our research is that we design the hydrogel electrolytes by introducing functional groups [specific groupings of atoms within molecules
that have their own characteristic properties] that carry either positive or negative charges,” Fan said. “Our idea is to use a hetero-hydrogel to mitigate
challenges on both the anode and the cathode sides of the zinc iodine batteries.”

A hydrogel boost

Fan explained that the purpose of this hydrogel modification is to ensure that when zinc accumulates on the anode side, it does so evenly.
</item 192>

<item 193>
Consistent policy is key to unlocking the climate tech boom, but the UK’s U-turn isn’t helping (TechCrunch, 2023-10-13T17:00:20+00:00)
because it offers the best possible place to make their vision happen.” Unless his long-term vision was only meant to last until the end of the summer, for
entrepreneurs, innovators and businesses to thrive and unlock the economic potential that comes from creating new industries, we need a consistent approach from
the government.

We have enormous fiscal potential. Within the U.K. climate tech community, we are working to create high-paying jobs and value for investors across just about
every asset class. And collectively — hell, individually — our solutions could genuinely change the world.

Of course, this is the common cause we should be united around. Our company is trying to move industry away from a reliance on fossil fuels to make chemicals,
among other things. But the impact of these political spasms and contradictions in our climate commitments has on, say, an EV battery business — which has just
seen the market demand for its output slide down the road by five years — isn’t hard to appreciate.
</item 193>

<item 194>
The new, ‘efficient’ Spotify has a very different approach to podcasting (The Verge, 2023-10-25T16:10:29+00:00)
CEO Daniel Ek echoed that sentiment. “We’re constantly finding new ways to bring more efficiencies out of the business… We’ve seen some improvements, but you
should expect us to continue to look for more improvements going forward because that’s just our modus operandi.”

While Ek and Vogel really hammered that “efficiency” theme (according to my transcript, they said the word more than 30 times over the course of the 50-minute
call), what was left unsaid about podcasting spoke louder. In the past, they would excitedly tout how many millions of podcasts were on the platform, the latest
new celebrity show, and the area’s explosive growth. But as investors have run out of patience for the time and money such ambitions required, the company’s
leadership changed its tune.

Rather than emphasizing, say, its new revenue sharing deal with Trevor Noah or the reliability of The Ringer, Ek pointed to Spotify’s new AI-driven translation
product.
</item 194>

<item 195>
Meltwater, the media monitoring startup, gets a $65M investment from Verdane (TechCrunch, 2023-12-18T10:54:31+00:00)
In that context, it’s notable that Verdane opted to invest in Fountain Venture rather than directly in Meltwater. That will give Verdane not only the stake in
Meltwater, but also a stake in Jobylon and whatever else Fountain and Lyseggen find interesting. That will, in turn, de-leverage a focus on just one business.
Verdane itself has only recently started to spread its wings to invest in startups across all of Europe and beyond: tying up with a partner to help direct it is
a very de-risked approach to take while trying to be more ambitious.

In terms of technology, companies like Meltwater are at a crossroads these days. The company would have had its roots out of the businesses where humans would
have physically sifted through piles of newspapers, daily, to clip mentions of a company’s name, collate those and send them on to those clients to help them
better track how they are being covered in the media.
</item 195>

<item 196>
Founders, are events useful? (TechCrunch, 2023-10-13T19:05:37+00:00)
Not Sonos fast there: Audio company Sonos scored a big $32.5 million win against Google a while back. Now it transpires that the company’s patents were deemed
unenforceable and invalid. Whoops. A federal judge threw out the $32.5 million win this week.

When it clicks, it really clicks: We took a deep look at Pixel 8, and our team discovered that it delivers solid performance and design upgrades. The camera got
a particularly enthusiastic shout-out, with Darrell declaring that Google’s Pixel 8 Pro camera is the new mobile photography champ, and Brian waxing lyrical
about the phone’s picture-snapper in “The camera’s still the thing.”

Who needs computers anyway?: It seems like all our mobile devices may be starting to cannibalize sales of personal computers — Ron reports that PC shipments
decline slows in Q3 2023 and that Apple’s sales plunge over 23%.

Let’s get together

Reddit’s API-powered chaos continues, but it appears that things are starting to resolve a little.
</item 196>

<item 197>
Alexis Ohanian says he’s a ‘techno optimist,’ despite social media’s impact on society (TechCrunch, 2023-10-31T17:21:47+00:00)
It won’t always be right, though. But it becomes the epicenter of where the conversation is. And then I’ll think what percentage of our population really wants
to earnestly take the breath and say, let me stop doomscrolling, and let me just wait until people can do the work, synthesize it and then help me react?” he
continued.

“We are also so plugged into all these storylines, whether it’s from traditional media, whether it’s from user-generated — someone on their phone, you know,
posting to a Telegram group. We are overwhelmed and overloaded, and it’s unfortunately appealing to the worst parts of a lot of our instincts,” Ohanian added.

In part, some of the issues around how social media platforms developed had to do with how the companies were originally developed. Ohanian, for example, shared
that Reddit grew out of his running of a forum site in college, when he believed that online community felt as real as offline.
</item 197>

<item 198>
Reliance Industries: With the stock having underperformed Nifty 50 in last three years, is it time to buy? (Business Line, 2023-12-09T13:15:42+00:00)
On these lines, RIL has identified green energy as its next growth opportunity. As the world moves away from conventional fossil-based energy sources, towards
cleaner and sustainable energy sources, the company is looking to capitalise on the huge demand potential for renewable power anticipated over the next few
decades.

The company has committed a whopping ₹75,000 crore investment into building a comprehensive green energy and green material ecosystem. At Jamnagar, it is
building a green energy complex spread over 5,000 acres of land which, according to the company, will be among the largest integrated renewable energy
manufacturing facilities globally. This will cost it ₹60,000 crore, while the balance ₹15,000 crore is being invested in partnerships, building future
technologies, value chain to be able to build an integrated renewable energy ecosystem. The company has already made several investments in companies that are
working on green energy technologies — such as battery technologies, solar cells/panels, clean mobility solutions, software tools for solar energy, etc.
</item 198>

<item 199>
If your startup doesn’t seem impossible at first, it’s not hard enough (TechCrunch, 2023-11-03T19:05:30+00:00)
Solve something that could at first seem impossible, and you may be on the right path. If there isn’t a very real chance of failure, you’re doing it wrong.

On that lighthearted rant, here’s what’s been cookin’ in the world of startups at TechCrunch this week!

Someone call security

If you haven’t been paying attention to what our cybersecurity team has been covering, you have been missing out. Zack, Lorenzo, and Carly are absolutely
crushing it. Allow me to make an impassioned plea for not missing their work.

When you think “essential services,” you might think water, electricity, and hospitals — but internet connectivity is increasingly important as the
infrastructure that ties together the fabric of society. As the conflict between Israel and Hamas continues, internet connectivity in Gaza took a severe hit.
Palestinian internet service provider NetStream reportedly collapsed due to a severe shortage of fuel supplies, while other providers such as Paltel and Mada Al
Arab are also facing serious connectivity issues.
</item 199>

<item 200>
6 VCs explain how startups can capture and defend marketshare in the AI era (TechCrunch, 2023-10-13T20:01:40+00:00)
That in and of itself is probably still largely unexplored territory that will see a lot of change and maturing in the next few years. One key aspect there
might be cost monitoring as well since companies like OpenAI charge largely “by the token,” which is a very different metric than most cloud computing.

What can be done to ensure industry-specific startups that tune generative AI models for a specific niche will prove defensible?
</item 200>
=== END ITEM id=b99df7bdbc3041e1 ===
