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

=== ITEM id=2ae055c2a7b18384 ===
Gold sentences and facts:
Sentence 0: Alongside the government’s thrust on ramping up renewable energy capacity, building incremental thermal capacity has also been a priority.
  Fact 0.0: The government has a thrust on ramping up renewable energy capacity.
  Fact 0.1: Building incremental thermal capacity is also a priority for the government.
Sentence 1: It calls for the tripling of renewable energy capacity globally by 2030, something that more than 100 countries had already pledged to do while negotiations were taking place last week.
  Fact 1.0: The referenced document calls for tripling renewable energy capacity globally by 2030.
  Fact 1.1: More than 100 countries had already pledged to triple renewable energy capacity globally by 2030.
  Fact 1.2: The countries' pledge was made while negotiations were taking place last week.

Retrieved items:
<item 1>
EU lawmakers bag late night deal on ‘global first’ AI rules (TechCrunch, 2023-12-09T02:28:09+00:00)
So it’s not the total carve out Mistral and its lobbyists have been pushing for.

Responding to news of the political deal last night, France’s digital minister’s office put out a statement attributed to Jean-Noël Barrot which said
(translated from French using AI): “We will be carefully analyzing the compromise reached today, and in the coming weeks we will ensure that the text preserves
Europe’s ability to develop its own artificial intelligence technologies, and safeguards its strategic autonomy.”

It remains unclear how much of a carve out Mistral’s business might enjoy under the deal agreed. Asked about this during the press conference, Artigas suggested
the French AI startup would — once commercialized — be likely to fit in the “low tier” for GPAIs, meaning it would have only limited transparency obligations,
since she said it does not hit the high capacity compute threshold triggering the systemic risk obligations (as she said it’s using what’s thought to be 10^23
of compute, not 10^25).
</item 1>

<item 2>
Biden’s AI EO hailed as broad, but not deep without legislation to match (TechCrunch, 2023-10-31T14:02:26+00:00)
And of course, the U.K. is not the EU. And that “more collaborative process” will likely take a few more years, and it’s unlikely the administration wants to
wait until then. But it might indeed have been more coherent and ally-like to have Harris discuss the EO at the summit. Her remarks (which will no doubt suggest
the need for international harmony in AI regulation, with the U.S. modestly taking the lead) will be streamed on November 1, and you should be able to tune in
here.
</item 2>

<item 3>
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
</item 3>

<item 4>
Biden’s AI EO hailed as broad, but not deep without legislation to match (TechCrunch, 2023-10-31T14:02:26+00:00)
“With this executive order and the standards implications through NIST, we would anticipate leadership from standards bodies versus legislators in the near
term.”

It is worth mentioning as well that the federal government is a major customer of today’s AI and tech products, and any company that intends to keep them as a
customer will want to color inside the lines for the immediate future.

Bob Cattanach, partner at legal mega-firm Dorsey and Whitney, added that the timing feels slightly off.

“…The Executive Order awkwardly preempts the voice of Vice President Harris at a U.K.-hosted Summit on AI later this week, signaling that White House concerns
over the largely unregulated space were so grave that Biden was prepared to alienate key allies by taking unilateral action rather than accept the delays
inherent in the more collaborative process currently underway in the EU.”

Alienate is perhaps a strong word for it. And of course, the U.K. is not the EU.
</item 4>

<item 5>
Japan’s prime minister Kishida says: ‘reassess our economy’ (Financial Times, 2023-10-01T23:01:09+00:00)
Large global funds are not the only ones to have had their interest in Japan piqued, says Keith Truelove, head of global markets at UBS Securities Japan.

“There is still a lot of dry powder on the sidelines,” he observes. “There is a lot of interest in Japan from family offices and from high net worth individual
investors, who value wealth preservation more highly than institutional investors — it’s really taking off now.”

“They took their time to decide if it was safe to invest in Japan again, because they need to get confidence in the idea that the Japan story will be more
sustainable this time,” Truelove adds. He notes that Japan has offered investors a number of false-dawns over the years, and the bar for deciding that ‘this
time is different’ remains high.

One of the most significant changes, say asset managers, is the fundamental shift in the way global funds now look at China.
</item 5>

<item 6>
U.S.-China relations are now more about crisis prevention (Cnbc | World Business News Leader, 2023-11-13T23:46:00+00:00)
Chinese Vice Premier He Lifeng also raised the issues during preparatory meetings with U.S. Treasury Secretary Janet Yellen in San Francisco on Nov. 10,
according to state media. "Aside from Taiwan, export controls are Beijing's top concern, but there is no political space in Washington roll back existing
controls," Gabriel Wildau, managing director at consulting firm Teneo, said in a note. "The immediate aftermath of the [Biden-Xi] meeting is likely to mark a
cyclical high point for bilateral relations," he said. "The key question is whether this high point extends into a plateau or whether political pressures
trigger a new cycle of deterioration," he said. "As previously discussed, the period since June has offered a window of opportunity to stabilize relations;
following the meeting, this window may close." Taiwan is set to hold its presidential election in January, and a more pro-independence winner could stir more of
Beijing's ire.
</item 6>

<item 7>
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
</item 7>

<item 8>
Hitting the Books: We are the frogs in the boiling pot, it's time we started governing like it. (Engadget, 2023-10-01T14:30:34+00:00)
To understand the dynamic, we need to take a closer look at the concept of energy democracy, as generally understood by the climate movement, and its tenets:
renewable, small-scale systems, and community control. The bitter irony of the current moment is that it’s not just rising authoritarianism that is blocking us
from good futures. It’s also our narrow and warped conceptions of democracy that are trapping us.

This article contains affilate links; if you click such a link and make a purchase, we may earn a commission.
</item 8>

<item 9>
Japan’s prime minister Kishida says: ‘reassess our economy’ (Financial Times, 2023-10-01T23:01:09+00:00)
The geopolitics of US-China tensions, chip wars, decoupling and “friendshoring” seem, in particular, to be working significantly in Japan’s favour. Asia-focused
global investment is rotating out of China and into Tokyo stocks, real estate and other assets, just as large parts of corporate Japan are engaging more
actively with shareholders than at any time in the past.

China, after years of stunning growth and investor attention, is very rapidly losing that sheen. Its economy is growing more slowly and the expected
post-pandemic rebound is proving elusive. On top of that, Beijing’s policymaking — with its sudden crackdowns on entire industries, like video games and private
tutoring, has generated a series of nasty surprises — and the unshakeable fear that others could occur at any time.

“You are seeing more interest in Japan from investors, who were primarily invested in China, as China has slowed and some of its economic policies have been
confusing and opaque,” says Kirk Neureiter, president of Fidelity Management & Research Japan.
</item 9>

<item 10>
Tires are saving us — and killing us, too (The Verge, 2023-11-17T13:45:00+00:00)
Track tires are pushed to their limits, resulting in better products for the road. In time, at least.

Many manufacturers have a self-imposed deadline for a shift to renewable sourcing for materials. Dunlop is promising 40 percent of its tires will be renewable
by the end of this decade and 100 percent by 2050. Bridgestone’s goal is also 2050 but is introducing models now with an increased focus on sustainability, like
the Turanza EV, made of 50 percent renewable and recycled materials.

How all of this factors into each manufacturer’s specialty blends is complicated, but generally, it breaks down like this:

“Natural rubber and synthetic rubber each represent about 25 percent of materials used in tire manufacturing. Fillers, primarily carbon black and silica,
represent an additional 25 percent,” Bridgestone’s Niaura says. “The remaining percentage consists of steel, textiles, oils, resins, and other ingredients used
to cure the tire or serve as anti-degradants.”
</item 10>

<item 11>
Consistent policy is key to unlocking the climate tech boom, but the UK’s U-turn isn’t helping (TechCrunch, 2023-10-13T17:00:20+00:00)
One of the most critical things for startups is research and development (R&D) tax credits. This was a lifeline that gave small, research-intensive companies
months of budget runway every year, as it effectively saw them get a third of the money spent in R&D back. The government announced it would be scrapping that
last year, and it is only thanks to a lobbying effort spearheaded by the Startup Coalition that, at the last minute, a portion of that tax credit was able to be
preserved.

Which leads to the third and most important point: A consistent climate policy. The impact of not having one is playing out in real time, right now. Sunak’s
public U-turn doesn’t just undermine science and play into the hands of the climate skeptics. It also plows headlong into the future of any climate tech company
whose launch plans have to be aligned around decarbonization timelines. This will damage economic confidence. People will lose jobs. And action, alas, will be
further delayed.
</item 11>

<item 12>
EU says incoming rules for general purpose AIs can evolve over time (TechCrunch, 2023-12-11T17:57:55+00:00)
Whether this is capturing GPT-4 or Gemini or others we are not here now to assert — because also, in our framework, it is the companies that would have to come
and self assess what the amount of FLOPs or the computing capacity they have used. But, of course, if you read the scientific literature, many will point to
these numbers as being very much the most advanced models at the moment. We will see what the companies will assess because they’re the best placed to make this
assessment.”

“The rules have not been written keeping in mind certain companies,” they added. “They’ve really been written with the idea of defining the threshold — which,
by the way, may change because we have the possibility to be empowered to change this threshold on the basis of technological evolution. It could go up, it
could go down and we could also develop other benchmarks that in the future will be the more appropriate to benchmark the different moments.”
</item 12>

<item 13>
Reliance Industries: With the stock having underperformed Nifty 50 in last three years, is it time to buy? (Business Line, 2023-12-09T13:15:42+00:00)
Reliance Jio: For one, with Reliance Jio emerging as the largest telecom services company in what is largely a duopolistic market (given survival issues at
Vodafone Idea) in India, the growth potential remains strong as 5G will drive advances over the next few years and new 5G enabled use cases will create guzzling
growth in data consumption, providing scope for higher ARPUs. Reliance Jio has offerings across the spectrum of wireless, wireline/broadband, enterprise/cloud
services and allied retail/enterprise digital offerings that make its services sticky for customers.

In such a scenario, its dominant position in telecom along with second player Bharti Airtel is likely well entrenched for the foreseeable future in India’s
digital ecosystem. These factors position it advantageously to sustain or increase its operating margins in a growing industry.
</item 13>

<item 14>
The world came tantalizingly close to a deal to phase out fossil fuels (The Verge, 2023-12-13T07:27:19+00:00)
The beginning of the end for fossil fuels?

“This text is a step forward on our path towards phasing out fossil fuels, but is not the historic decision we hoped for.”

More than 100 countries came to the table pushing for an official agreement to “phase out fossil fuels.” Doing so would address a glaring omission in the 2015
Paris accord, which never actually mentions coal, oil, or natural gas despite being an international agreement to stop global warming. Alas, countries still
aren’t facing the root of the problem.

Bringing the deal to the finish line required nearly 200 countries to agree on the same language. Ultimately, draft language explicitly calling for the phaseout
of fossil fuels was stricken from the final text of agreements brokered at this year’s climate talks. What the world got instead is a weaker call for
“transitioning away from fossil fuels in energy systems, in a just, orderly and equitable manner, accelerating action in this critical decade.”
</item 14>

<item 15>
Trump and the GOP are trying to drive a wedge between autoworkers and EVs (The Verge, 2023-09-28T16:37:13+00:00)
And his promises to prevent auto factories from shutting down largely failed.

Still, Biden has his work cut out for him as he seeks to shore up support among working-class families. Biden became the first modern president to visit a
picket line this week when he stood alongside striking UAW members in Wayne County, Michigan. Biden told workers they “deserve a significant raise,” citing the
record profits made by the Big Three automakers, Ford, GM, and Stellantis.

“It’s their responsibility to use public funding in ways that serve the public and planetary good”

But his efforts to frame the EV transition as good for workers as it will be for the environment is still a work in progress. Striking UAW members may be
skeptical about whether EVs are affordable or practical enough for themselves, but that reflects widely held attitudes about the rapid shift to electric. And
that skepticism can’t be ignored — which is why the Biden administration is prioritizing billions in federal funding for the installation of a robust EV
charging network.
</item 15>

<item 16>
Strategizing for sustainable development (Business World, 2023-11-05T11:26:10+00:00)
For this, the economy must grow its per capita income above the threshold set by the World Bank, which means a gross national income (GNI) per capita of at
least $4,466. In 2022, the Philippines achieved a GNI per capita of $3,950.

The second is to lower the poverty level from 18.1% in 2021 to single digits by 2028 — the end of the term of the current administration. Both indicators
require high growth rates. For the next year through 2028, the government pencils the growth rate between 6.5% and 8%.

Growth is expected to be investment-led with the implementation of structural changes such as the Corporate Recovery and Tax Incentives for Enterprises (CREATE)
law, which lowered the corporate income tax rate, and the amendments to the Public Service Act (PSA), Foreign Investment Act (FIA), and Retail Trade
Liberalization Act (RTLA), which further liberalized the economy. The new legislation is expected to attract more local and foreign investment, especially in
the liberalized sectors.
</item 16>

<item 17>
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
</item 17>

<item 18>
The fate of US venture capital in China teeters on uncertainty (TechCrunch, 2023-11-25T09:32:47+00:00)
The number of deals nearly halved to 595, and the share of deals with U.S. investor participation dropped to 18.2% in 2022 after hovering above 30% for half a
decade.

The scaleback is most notable in prolific investors like Sequoia Capital China, which recently changed its name to HongShan after splitting off its China
operation. Despite its proactive move to decouple, Sequoia still faces scrutiny from the U.S. government over its decades of activity in China. For the first
three quarters this year, HongShan completed just 47 deals, compared to 99 deals in the same period of 2022, according to Crunchbase data.

The reversing turtles

As China’s domestic investment appeal wanes, some investors start to look for opportunities beyond its borders. Rather than a complete departure, they are
merely following the footsteps of Chinese talent who have already embarked on global expansion. (We’ve covered the topic extensively here and here.)
</item 18>

<item 19>
India to be one of world's fastest growing economies over next decade (Zee Business, 2023-10-14T12:17:33+00:00)
China's “decline,” as some have begun to call the conclusion of the country's four-decade-long economic boom, opens new opportunities for the Indian economy and
other developing and emerging countries.

Earlier this year, India reached another milestone when its population officially surpassed that of China, which had been the world's most populous country for
more than 300 years.

While China's shrinking, rapidly aging population is likely to impede economic growth and may curtail its geopolitical ambitions, India -- one of the world's
youngest countries, with a median age of 28.2 -- is poised to reap a huge demographic dividend, the article said.

But the driving force behind India's emergence as a major global power is its rapid economic growth. While India's gross domestic product is still smaller than
China's, the country is currently the world's fastest-growing major economy and is projected to account for 12.9 per cent of global growth over the next five
years, surpassing the United States' 11.3 per cent share, the article said.
</item 19>

<item 20>
Reliance Industries: With the stock having underperformed Nifty 50 in last three years, is it time to buy? (Business Line, 2023-12-09T13:15:42+00:00)
On these lines, RIL has identified green energy as its next growth opportunity. As the world moves away from conventional fossil-based energy sources, towards
cleaner and sustainable energy sources, the company is looking to capitalise on the huge demand potential for renewable power anticipated over the next few
decades.

The company has committed a whopping ₹75,000 crore investment into building a comprehensive green energy and green material ecosystem. At Jamnagar, it is
building a green energy complex spread over 5,000 acres of land which, according to the company, will be among the largest integrated renewable energy
manufacturing facilities globally. This will cost it ₹60,000 crore, while the balance ₹15,000 crore is being invested in partnerships, building future
technologies, value chain to be able to build an integrated renewable energy ecosystem. The company has already made several investments in companies that are
working on green energy technologies — such as battery technologies, solar cells/panels, clean mobility solutions, software tools for solar energy, etc.
</item 20>

<item 21>
Trump and the GOP are trying to drive a wedge between autoworkers and EVs (The Verge, 2023-09-28T16:37:13+00:00)
Affordability is still a major concern, but vehicle prices are going up across the board, both for EVs and for gas vehicles. And automakers are still losing
billions of dollars each year on EVs, with their gas-vehicle profits being redirected into the enormous investments needed to fund the transition.

What is clear is that nothing is likely to stop the EV train now that it’s in motion. The automakers are committed, and UAW leadership wants to ensure that
workers get to share the profits. And China looms large over everything, with the country producing the bulk of the components that go into EVs — a major
concern of the union.

What isn’t clear is whether Trump’s plan to drive a wedge between autoworkers and environmentalists will pay off. In his speech Wednesday, Trump tried to play
up the division, heaping blame on Biden and the Democrats for the uncertainty around EVs.

“The auto industry is being assassinated,” Trump said, according to Detroit News.
</item 21>

<item 22>
Why Gogoro picked India as its new go-to market (TechCrunch, 2023-12-19T04:10:35+00:00)
Why Gogoro picked India as its new go-to market The Taiwanese company aims to put billions of dollars into the world's biggest two-wheeler market

Gogoro co-founder and CEO Horace Luke wants to “go big” in India even as the Taiwanese company faces challenges in its home country.

The potential of India, it seems, is simply too ripe to ignore and not just because it’s the world’s biggest two-wheeler market, where 15 million to 20 million
new two-wheelers hit the road every year. Luke also sees the world’s most populous country as a launch pad that will accelerate its global expansion in other
markets. It’s not a bad tactic, considering India is already on a spree to become a competitive manufacturing hub for all major international brands and
products, from smartphones to satellites.

Earlier this month, Gogoro made its first commercial entry into India with the introduction of its battery-swapping network and smartscooters after running
pilots and investing millions of dollars in the country.
</item 22>

<item 23>
Strategizing for sustainable development (Business World, 2023-11-05T11:26:10+00:00)
Noel P. Rabaja the strategy and transactions (SaT) service leader of SGV & Co.
</item 23>

<item 24>
Why Gogoro picked India as its new go-to market (TechCrunch, 2023-12-19T04:10:35+00:00)
“Taiwan has always been a pilot for us,” Luke stated. “It has always been a market where we used to develop the technology, develop the system so that when we
do come to India, we’re ready. And so that’s where the pivot point now is.”

He compared that gasoline in Taiwan has been subsidized to the level that it is available at an average price of 0.85 cents per liter, significantly less than
the average price of $1.4 per liter in India, above the global price of $1.22.

Although Gogoro is optimistic about its India launch, the country has a relatively small market for EVs, accounting for only 3.7% of the country’s total
automotive market. Electric scooters in the country capture 90% of the total EV sales, but that is just about 5% of the overall two-wheeler market. The Indian
government has allocated billions of dollars in subsidies and discounts to attract manufacturers and commuters for EVs.
</item 24>

<item 25>
NTPC: Why investors can accumulate this stock (Business Line, 2023-11-11T16:26:58+00:00)
More than 90 per cent of its revenue is tied to long-term power purchase agreement (PPA) under cost-plus based tariff regime, which ensures pass-through of
costs such as plant capacity charge, supplementary capacity charge (emission control system cost), interest on loan, interest on working capital and energy cost
(fuel) and allows ROE (Return on equity) of 15.5 per cent over and above these costs.

The complete recovery of capacity charges is allowed when the plant shows technical availability (plant availability factor) over and above the normative level
i.e. typically 85 per cent wherein the plant should be technically available to generate power with sufficient coal in place. However, do note that pass-through
is allowed subject to normative parameters and provisions defined in the PPA.
</item 25>

<item 26>
EU lawmakers bag late night deal on ‘global first’ AI rules (TechCrunch, 2023-12-09T02:28:09+00:00)
So I think we delivered.”

“We have always been questioned whether there is enough protection, whether there is enough stimulant for innovation in this text, and I can say, this balance
is there,” added Tudorache. “We have safeguards, we have all the provisions that we need, the redress that we need in giving trust to our citizens in the
interaction with AI, in the products in the services that they will interact with from now on.

“We now have to use this blueprint to seek now global convergence because this is a global challenge for everyone. And I think that with the work that we’ve
done, as difficult as it was — and it was difficult, this was a marathon negotiation by all standards, looking at all precedents so far — but I think we
delivered.”

The EU’s internal market commissioner, Thierry Breton, also chipped in with his two euro-cents — describing the agreement clinched a little before midnight
Brussels’ time as “historic”. “It is a full package. It is a complete deal.
</item 26>

<item 27>
Biden’s AI EO hailed as broad, but not deep without legislation to match (TechCrunch, 2023-10-31T14:02:26+00:00)
Senator Mark Warner of Virginia said he was “impressed by the breadth” of the order, though, he implies, not the depth.

“I am also happy to see a number of sections that closely align with my efforts around AI safety and security and federal government’s use of AI,” he said in a
statement. “At the same time, many of these just scratch the surface – particularly in areas like health care and competition policy. While this is a good step
forward, we need additional legislative measures, and I will continue to work diligently…” etc.

Given the state of the legislature and the fact that an incredibly contentious election period is upcoming, it will be a miracle if any substantive law
whatsoever is passed in the near future, let alone a potentially divisive and complex bill like AI rules.

Paul Barrett, deputy director of the NYU Stern Center for Business and Human Rights, acknowledged both sides of the issue.

“President Biden is sending a valuable message that certain AI systems create immediate risks that demand immediate attention.
</item 27>

<item 28>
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
</item 28>

<item 29>
Meta and IBM form an AI Alliance, but to what end? (TechCrunch, 2023-12-05T13:58:12+00:00)
Well — confusingly — the Partnership on AI is in fact a member of the AI Alliance. The Alliance says that it plans to “utilize pre-existing collaborations”
(including the Partnership on AI’s, presumably) to “identify opportunities that develop open AI resources that meet the needs of business and society equally
and responsibly,” a press release shared last week with TechCrunch reads.

The AI Alliance’s members will first form working groups, a governing board and a technical oversight committee dedicated to advancing areas like AI “trust and
validation” metrics, hardware and infrastructure that supports AI training and open source AI models and frameworks. They’ll also establish project standards
and guidelines, and then partner with “important existing initiatives” — initiatives conspicuously not named in the press release — from government, nonprofit
and civil society organizations “who are doing valuable and aligned work in the AI space.”

If that sounds a lot like what the inaugural members of the Alliance were already doing independently, you’re not wrong.
</item 29>

<item 30>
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
</item 30>

<item 31>
Why Gogoro picked India as its new go-to market (TechCrunch, 2023-12-19T04:10:35+00:00)
However, these benefits only remain in place for a short time, and some disruption due to the changes in their structure has recently been seen in the electric
two-wheeler market.

Yet, Gogoro — similar to other players in the EV market — is bullish since the Indian government has targeted 30% EV adoption by 2030. Gogoro’s approach to
considering India as a manufacturing hub will also likely appeal to the government and help the company shift some of its production from China and enter new
markets.

It’s important to note that although Gogoro’s revenue dropped significantly in the last quarter, its battery-swapping service continued to grow, with a revenue
of $33.6 million, up 10.4% year-on-year. As the company looks to collaborate with other vehicle manufacturers in India for its battery-swapping technology, it
could be a mutually beneficial move for both Gogoro and automobile players. Indian automotive players actively seek solutions to reduce charging time and offer
efficient alternatives to ICE (internal combustion engine) vehicles.
</item 31>

<item 32>
Strategizing for sustainable development (Business World, 2023-11-05T11:26:10+00:00)
This plan gradually narrows the deficit to 3% of GDP by 2028, down from 7.3% in 2022, such that the debt-to-GDP ratio is reduced from nearly 61% in 2022 to a
more sustainable level of at most 53% by 2028.

DEBT MANAGEMENT

The National Government’s debt was less than 40% before the pandemic struck. It expended much of its fiscal space combatting the pandemic, incurring debt and
large budget deficits. While the current 61% debt-to-GDP ratio may be manageable for an emerging economy like the Philippines for some time, the country may not
have the fiscal space to respond to another potential domestic or external shock. If the debt continues to rise more than the economy, risks will increase, and
the government may “crowd out” private investment as it competes with the private sector for funds to service its debt.

The planned fiscal consolidation entails harmonizing the revenue needs with the promotion of investment through the structure and administration of the reformed
incentive system.
</item 32>

<item 33>
India to be one of world's fastest growing economies over next decade (Zee Business, 2023-10-14T12:17:33+00:00)
The seventeenth round of the FICCI-IBA survey was carried out for the period January to June 2023. A total of 24 banks including public sector, private sector
and foreign banks participated in the survey. These banks together represent about 79 per cent of the banking industry, as classified by asset size.

The Indian economy posted an impressive 7.2 per cent growth in the financial year ended March 2023 and 7.8 per cent in first quarter of current fiscal year.
Credit growth also continued to rise, signalling robust demand conditions in the Indian economy, as well as banks' improved appetite towards retail borrowers.

The health of the banking sector has witnessed an encouraging turnaround, marked by healthier bank balance sheets and gross NPA ratio at a decade low.

The survey findings show that long term credit demand has seen continued growth in sectors such as Infrastructure, textiles and chemicals. food processing and
metals.

Iron & steel have also witnessed accelerated long-term loan disbursements in the past six months.
</item 33>

<item 34>
Tesla ‘digs its own grave with the Cybertruck,’ Convoy collapses and Rivian scores a win at Rebelle (TechCrunch, 2023-10-22T19:15:29+00:00)
California-based EV startup Pebble unveiled a prototype of its flagship all-electric travel trailer. The $100,000 EV is designed to support a digital nomad
looking to get lost in the wilderness — it can live off-grid for seven days.

Commercial EV startup REE Automotive has reported an order book that now totals $25 million for its modular battery EV platforms, dedicated to B2B customers.

About 10,000 of Rivian’s all-electric vans are delivering packages throughout the U.S. for Amazon.

Tesla has urged the Biden administration to adopt stricter fuel economy standards than the NHTSA has proposed. Most other automakers have already said the
NHTSA’s proposal was unfeasible, so Tesla’s call on regulators to double down seems to be yet another way the EV maker can one-up its competitors.

Toyota has also joined the NACS bandwagon. The automaker will build certain Toyota and Lexus vehicles from 2025 onward with an NACS port.
</item 34>

<item 35>
NTPC: Why investors can accumulate this stock (Business Line, 2023-11-11T16:26:58+00:00)
Coal supply during H1FY24 was 113 MMT, including 4 MMT of imported coal. The coal consumption during the corresponding previous period was 112 MMT, including 10
MMT of imported coal.

The company has reported flattish revenue growth in H1FY24 reaching close to ₹88,058.44 crore. This has been on account of shutdown in certain plants due to
repair work and grid restrictions, which is expected to improve, going forward, in the upcoming quarters, as per the management. The company saw a YoY growth of
around 18 per cent in EBITDA reaching ₹25,091 crore and thereby EBITDA margins expanded from 25 per cent to 29 per cent on a YoY basis. This has been mainly on
account of lower fuel cost due to reduced share of imported coal. The imported coal price rose steeply in FY23, the pass-through of which might not have been
allowed completely, which resulted in decline in margins in FY23.
</item 35>

<item 36>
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
</item 36>

<item 37>
India to be one of world's fastest growing economies over next decade (Zee Business, 2023-10-14T12:17:33+00:00)
In this challenging environment, Indian real GDP growth, estimated to be 6.2 per cent y/y in real terms in FY24, is resilient. High frequency indicators suggest
strong construction and infrastructure activity, and soaring urban demand.

Manufacturing production has been unusually strong in Q2FY24, especially in infrastructure-oriented structures such as cement and steel. Power supply grew
vastly in Q2 after a tepid Q1, helped by a dry August 2023 and buzzing industrial activity.

Both the Union and States have front ended capex in H1FY24, and this remains the engine of expansion. Capital expenditure was up 48 per cent y/y for the Union
in the same period. Reports suggest capex of major states was also up 45 per cent y/y in 5MFY24.

Carrying forward this capex in H2FY24 would be important to sustain the multiplier. The fiscal deficit for the 5MFY24 stood at 36% of the FY24BE.
</item 37>

<item 38>
India to be one of world's fastest growing economies over next decade (Zee Business, 2023-10-14T12:17:33+00:00)
The IMF. in its latest update. has said that India is one of the large emerging economies that has been doing better than expected.

The IMF said India has been doing better for a while now and that India is, in fact, one of the growth engines in the world economy at this point.

The IMF said important divergences are appearing. The slowdown is more pronounced in advanced economies than in emerging markets and developing economies. Among
the advanced economies, the US has been revised up, with resilient consumption and investment, while the euro area has been revised down, as tighter monetary
policy and the energy crisis took a toll.

There is divergence also among emerging markets and developing economies, with China facing growing headwinds, while Brazil, India. and Russia are revised up.

After two years of rapid economic growth in 2021 and 2022, the near-term economic outlook for India is for continued rapid expansion during 2023-24, underpinned
by strong growth in private consumption and investment, S&P Global Market Intelligence said in a recent update.
</item 38>

<item 39>
Why Gogoro picked India as its new go-to market (TechCrunch, 2023-12-19T04:10:35+00:00)
Talking on the sidelines with Luke at the company’s event, it’s clear his ambitions stretch beyond this initial debut.

Founded in 2011 by former HTC executives Luke and Matt Taylor, Gogoro considers itself the Android of all EVs. It offers its proprietary technology to other
automobile manufacturers alongside selling its own branded scooters with swappable batteries. The company already operates in markets in China, Indonesia,
Singapore, Israel and the Philippines — alongside its hometown in Taiwan.

The company has picked India as a strategic market from where it can reach a number of new users and enter new markets, starting with neighboring country Nepal,
Luke said at the company’s launch in New Delhi.

The new developments are on the heels of Gogoro’s earlier India announcements, including the early battery-swapping pilot in Delhi, a partnership with Belrise
Industries to invest a total of $2.5 billion in Maharashtra to build its battery-swapping infrastructure and network in the western peninsular state and $25
million investment in electric fleet management startup Zypp Electric.
</item 39>

<item 40>
The world came tantalizingly close to a deal to phase out fossil fuels (The Verge, 2023-12-13T07:27:19+00:00)
“COP28 is now on the verge of complete failure.”

That brings us back to the language coming out of COP28 to phase down unabated coal. Using the word “unabated” — whether for coal, oil, or gas — carves out a
huge loophole for fossil fuels. It means that polluters can continue burning fossil fuels as long as they pair it with emerging technologies that capture
greenhouse gas emissions (though typically not 100 percent of those emissions) that are still unproven at scale.

“This text is a step forward on our path towards phasing out fossil fuels, but is not the historic decision we hoped for ... given the overwhelming momentum
among countries in support of a renewable energy package and a long overdue fossil fuel phase out, we needed a far more ambitious result.” Andreas Sieber,
associate director of policy and campaigns for environmental group 350.org, said in a statement before the draft agreement was finalized at the conference’s
closing plenary.
</item 40>

<item 41>
Japan’s prime minister Kishida says: ‘reassess our economy’ (Financial Times, 2023-10-01T23:01:09+00:00)
“Deployment of capital to China has been a bit more risky in terms of eventual outcome of investment decisions, given that lack of clarity.” But interest in
Japan has not only come about because of the push away from China, he adds.

Japanese companies are increasingly aligning themselves with the interests of shareholders in a way that once seemed unlikely. Part of that, he says, is
generational. Companies that replace their chief executive on five or seven year cycles now have leaders that reached their positions after the establishment of
Japan’s stewardship code (in 2014) and corporate governance code (2015). Many have a very different view of the role of a chief executive than their
predecessors did.

“I think that Japan, in terms of the unifying message that companies and the Tokyo Stock Exchange are sending out, now gives a lot more confidence about where
they are deploying capital,” says Neureiter. “So people looking at the region are finding Japan incrementally more attractive.
</item 41>

<item 42>
India to be one of world's fastest growing economies over next decade (Zee Business, 2023-10-14T12:17:33+00:00)
India's strong FDI inflows have been boosted by large inflows of investments from global technology MNCs such as Google and Facebook that are attracted to
India's large, fast-growing domestic consumer market, as well as a strong upturn in foreign direct investment inflows from manufacturing firms.

Overall, India is expected to continue to be one of the world's fastest growing economies over the next decade. This will make India one of the most important
long-term growth markets for multinationals in a wide range of industries, including manufacturing industries such as autos, electronics and chemicals to
services industries such as banking, insurance, asset management, health care and information technology, it added.

Brahma Chellaney, professor of strategic studies at the New Delhi-based Center for Policy Research, wrote in a recent article that as India's geopolitical,
economic and cultural clout grows, so does its global footprint.
</item 42>

<item 43>
The world came tantalizingly close to a deal to phase out fossil fuels (The Verge, 2023-12-13T07:27:19+00:00)
It calls for the tripling of renewable energy capacity globally by 2030, something that more than 100 countries had already pledged to do while negotiations
were taking place last week. Leading up to the conference, the world’s biggest greenhouse gas polluters — the US and China — committed to working toward that
goal together when each country’s climate envoys met in California in November.

The science is clear

There’s a lot of science underpinning these kinds of negotiations. The world, on average, is about 1.2 degrees Celsius hotter than it was before the industrial
revolution. That might not sound like much, but it’s enough to drive more devastating hurricane and wildfire seasons, and suck drought-vulnerable places dry
while displacing other communities faced with rising tides.
</item 43>

<item 44>
Reliance Industries: With the stock having underperformed Nifty 50 in last three years, is it time to buy? (Business Line, 2023-12-09T13:15:42+00:00)
While it’s up in the air as to whether green energy investments will reap same dividends as RIL’s telecom and retail forays, the good thing for investors is
that market is hardly assigning any value to this business at current levels. Hence, there is scope for significant upside down the years from this business if
the company repeats the success it has had in its other businesses.

Valuation

Reliance Industries currently trades at 24 times its trailing twelve-month earnings. While this is above RIL’s pre-Covid three-year average valuation of around
20 times, given growth delivered by telecom and retail businesses post Covid, there is scope for further re-rating.

SOTP: Reliance Retail Ventures, which is the flagship company, is currently valued at about $100 billion (₹8.3 lakh crore), based on recent transactions. RIL
has an 83 per cent stake in it.
</item 44>

<item 45>
Reliance Industries: With the stock having underperformed Nifty 50 in last three years, is it time to buy? (Business Line, 2023-12-09T13:15:42+00:00)
With the stock still leaving some money on the table at current levels, long-term investors can accumulate it on dips for four reasons — one, reasonable
valuations; two, being at pole position in India’s high-growth digital and retail business; three, potential for large-scale value creation, similar to its
digital and retail forays, in the renewable energy space (not reflected in current valuations); four, stable O2C business.

Growth engines

The launch of Jio’s data services in 2016, maturation of the retail business and subsequent stake sales in FY21 were the key catalysts that drove the stock’s
outperformance in the last six years. Although there has already been a significant re-rating in valuation the markets have assigned to both businesses, scope
for further outperformance from these businesses remains, given the opportunity ahead.
</item 45>

<item 46>
Japan’s prime minister Kishida says: ‘reassess our economy’ (Financial Times, 2023-10-01T23:01:09+00:00)
“I would urge you to evaluate what we are doing in my country, look at the underlying strength of our economy and our plans for the future and then invest in
Japan,” Kishida said in a recent speech at the Economic Club of New York.

On the face of it, the Tokyo conference guests have been told by various experts that the stars do appear aligned in Japan’s favour, both on its own merits and
in comparison with what is happening around it. But, because so many global funds have diverted expertise away from Japan in recent years, they are concerned
that they need to know more, as a matter of urgency.

“There is heightened interest in Japan after what has been, for many, a long period of not being focused on that country,” says Paul Hitchens, the head of the
Japan research department at Jefferies, which hosted a major investor conference in Hong Kong.
</item 46>

<item 47>
Cruise hits the brakes on driverless, UAW makes progress and more EV backpedaling (TechCrunch, 2023-10-30T10:15:24+00:00)
Anyone spotting a trend here?

Nikola, the electric and hydrogen-powered heavy truck maker, was awarded $165 million from its founder and former executive chairman, Trevor Milton, in an
arbitration proceeding.

Nio has opened its 2,000th Power Swap Station in China, nearing its goal to build 2,300 stations by the end of 2023. The company has expanded on its strategy of
swapping out EV batteries, rather than charging them, an infrastructure-intensive process that has the potential to make topping up a battery as quick as
filling up a gas tank.

Tesla has the attention of the U.S. Department of Justice — again. This time it has received requests for information, including subpoenas from the DOJ related
to perks, the advertised range of its EVs and personnel decisions.

In-car and mobile tech

Google Maps and Waze stopped live traffic updates in Israel and the Gaza Strip at the request of the Israel Defense Forces.
</item 47>

<item 48>
Consistent policy is key to unlocking the climate tech boom, but the UK’s U-turn isn’t helping (TechCrunch, 2023-10-13T17:00:20+00:00)
If giants like Ford are feeling the frustration, imagine the mood at a small green tech startup.

So what’s the play? How can the government support those striving against an increasingly insecure (and insincere) backdrop?

The response of any tech company impacted by last week’s news surely has to be this.

First, we need a consistent macroeconomic policy. This has a major impact on startups raising and deploying capital into climate R&D. The global economic
contraction has made it difficult for these businesses to raise any money. Overall approaches to the economy have trickle-down effects on how we, as businesses,
make money and run our operations. Right down to salaries, which alone are hard to keep up with inflation-based pay rises.

The second is a consistent tax policy. One of the most critical things for startups is research and development (R&D) tax credits.
</item 48>

<item 49>
Digital twin market: Analyzing growth and 4 emerging trends (Iot Business News, 2023-11-18T16:01:30+00:00)
Trend 4: Initiatives promoting interoperability of digital twins across systems from different vendors

Agreement on integration standards among the various digital twin technology providers is crucial for building cross-system digital twins. With standards,
manufacturers can offer services that can be applied to unique situations with other digital twin technology and software.

Recognizing this, countries and industry organizations have taken several steps to address this need:

Plattform Industrie 4.0 and CESMII

Plattform Industrie 4.0 and the Clean Energy Smart Manufacturing Innovation Institute (CESMII) partnered to establish standards for manufacturers in Germany and
the United States to better enable smart, sustainable competition. The partnership addressed similar challenges related to Industry 4.0 and Smart Manufacturing.
</item 49>

<item 50>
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
</item 50>

<item 51>
NTPC: Why investors can accumulate this stock (Business Line, 2023-11-11T16:26:58+00:00)
For FY25 and FY26 it will be on similar lines while capex will shoot up on account on growth in renewable-related capex post then as per the management.

During our previous call, we highlighted that NTPC was attempting to monetise its stake in its renewable energy arm NTPC Green Energy Ltd (NGEL) by way of
selling stake to a strategic partner. However, during Q1FY24 earnings call, management highlighted that the company is now looking to unlock value by way of IPO
rather than onboarding strategic investor. However, the timeline is not yet certain as it will depend on market-based factors and within how much time
substantial RE capacity is there on the ground.

The company has a D/E of around 1.24 times as on H1FY24 and can, on account of its stable business model, access debt at a cheaper rate as compared to private
power generation companies. The reasonable D/E gives NTPC scope for further debt financing to fund its capex requirements.
</item 51>

<item 52>
India to be one of world's fastest growing economies over next decade (Zee Business, 2023-10-14T12:17:33+00:00)
Iron & steel have also witnessed accelerated long-term loan disbursements in the past six months. Infrastructure is witnessing an increase in credit flow with
67 per cent of the respondents indicating an increase in long-term loans as against 57 per cent in the previous round.

The survey suggests that the outlook on expectation on growth of non-food industry credit over next six months is optimistic with 42 per cent of the
participating banks expecting non-food industry credit growth to be above 12 per cent (as compared to 36 per cent in the previous round).

Rajan Jain, Head, Credit Research, SBI Caps, said in a note that whether the yield curve dynamics mean the US is moving to a structurally higher-rate economy
vs. post GFC normal remains a moot question, with important implications for investment demand and system risk.

These movements have had a cascading effect on global economies, which have seen routs in their respective bond markets, besides a fresh round of currency
depreciation.
</item 52>

<item 53>
Consistent policy is key to unlocking the climate tech boom, but the UK’s U-turn isn’t helping (TechCrunch, 2023-10-13T17:00:20+00:00)
People will lose jobs. And action, alas, will be further delayed.

In the end, it’s simple: Inconsistency breeds uncertainty. So give us consistency. It is possible for our sector to succeed in spite of bad policies. But to
thrive, we need consistent resolutions and behavior from a government that actually cares about leading in this critical fight. Given the colossal stakes, which
were at least recently taken seriously, is that really asking too much?
</item 53>

<item 54>
Why Gogoro picked India as its new go-to market (TechCrunch, 2023-12-19T04:10:35+00:00)
Gogoro is in talks with various local and global players to expand its business and presence in India, Luke stated without sharing any names. The company is
already working with domestic manufacturers to produce its components locally, which it currently assembles at a facility in Maharashtra in partnership with
Foxconn. It is also looking to partner with Indian and global automobile manufacturers who can deploy its technology, helping to grow its business in the
country.

The company has about 11 vehicle manufacturers in Taiwan that are building vehicles of different sizes and configurations based on its standard battery size,
the executive said. These include the likes of Suzuki, Yamaha, and Aeon Motor, among others. He indicated that some of these may come to India along with
Gogoro’s swappable battery technology over time.

“Everybody’s waiting for me to bring the network,” Luke said without divulging specific details. “Once the network goes live, [the partners will] bring in their
capacity and capability.”
</item 54>

<item 55>
Japan’s prime minister Kishida says: ‘reassess our economy’ (Financial Times, 2023-10-01T23:01:09+00:00)
Japanese prime minister Fumio Kishida will appear this week at a series of events aimed at attracting foreign investment © AFP via Getty Images

There are distinctive catalysts for that, he adds — noting a recent push by the Tokyo Stock Exchange for companies to improve their capital efficiency, and the
high profile decision of Warren Buffett to invest heavily in five of Japan’s largest trading houses.

Hitchens says: “Is there some healthy scepticism? Yes. However, global investment firms know that they need to invest and build their offerings in Japan to meet
the growing appetite, and that they need to pay attention to an equity market at a 33-year high.”

Topix, Japan’s main stock index, has risen more than 25 per cent this year, outperforming almost all the world’s developed market indices and, as some
conference attendees admit, creating a “fear of missing out” on a rally that may have significantly further to go.
</item 55>

<item 56>
Consistent policy is key to unlocking the climate tech boom, but the UK’s U-turn isn’t helping (TechCrunch, 2023-10-13T17:00:20+00:00)
because it offers the best possible place to make their vision happen.” Unless his long-term vision was only meant to last until the end of the summer, for
entrepreneurs, innovators and businesses to thrive and unlock the economic potential that comes from creating new industries, we need a consistent approach from
the government.

We have enormous fiscal potential. Within the U.K. climate tech community, we are working to create high-paying jobs and value for investors across just about
every asset class. And collectively — hell, individually — our solutions could genuinely change the world.

Of course, this is the common cause we should be united around. Our company is trying to move industry away from a reliance on fossil fuels to make chemicals,
among other things. But the impact of these political spasms and contradictions in our climate commitments has on, say, an EV battery business — which has just
seen the market demand for its output slide down the road by five years — isn’t hard to appreciate.
</item 56>

<item 57>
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
</item 57>

<item 58>
Reliance Industries: With the stock having underperformed Nifty 50 in last three years, is it time to buy? (Business Line, 2023-12-09T13:15:42+00:00)
The stock of India’s most valued company, Reliance Industries (RIL), after a decade-long underperformance — from 2007 to 2017 — has managed to treble over the
last six years.

However, when you look at the stock on a three-year basis, RIL with 11 per cent CAGR returns (including the value of demerged Jio Financial Services), has
underperformed Nifty 50 which has delivered CAGR returns of a little over 14 per cent in the same time period. This however is nothing to fret about. The stock
of RIL has typically tended to underperform whenever the company has been in a heavy investment phase, something that it has embarked on in its green energy
ventures.
</item 58>

<item 59>
Consistent policy is key to unlocking the climate tech boom, but the UK’s U-turn isn’t helping (TechCrunch, 2023-10-13T17:00:20+00:00)
Then came the nadir of the last few weeks.

Last week, with the government’s already infamous U-turn on its green pledges, the nation joined in a consternated chorus with global leaders to lament the
prime minister’s short-sighted choice. Sunak has pushed back the British net-zero transition timeline by at least five years.

The first and most galling concern is, obviously, the consequences for the future of our species on this planet. The next biggest issue, currently being voiced
by leaders across industries and especially within the climate tech and climate finance sectors, is the message it sends out to those of us in the trenches
actually trying to build technology to change the world and enable a sustainable future.

That message is loud and clear: The U.K. government isn’t willing to be consistent when it comes to climate crisis response policy, which, aside from capital
and the support of nascent tech markets, is one of the most critical things anyone in our sector can hope for.
</item 59>

<item 60>
U.S.-China relations are now more about crisis prevention (Cnbc | World Business News Leader, 2023-11-13T23:46:00+00:00)
But both sides are still waiting for more action. "The current trend in China-U.S. relations is one of easing," said Shen Yamei, director of the department for
American Studies and an associate research fellow at the China Institute of International Studies. "This easing is a relaxation of the atmosphere," she said in
Mandarin, translated by CNBC. "No actual changes have occurred." She pointed out, however, that the establishment of many new communication channels means there
is much to look forward to.

Export controls

During this week's meeting, Shen expects the Chinese side to bring up U.S. export controls and investment restrictions. The Biden administration has restricted
U.S. companies from selling high-end tech, primarily in semiconductors, to Chinese companies and sought to curb U.S. investments in such Chinese tech. U.S.
Commerce Secretary Gina Raimondo in a trip in August had "said no" to China's requests to reduce the controls and called the them "matters of national
security."
</item 60>

<item 61>
The fate of US venture capital in China teeters on uncertainty (TechCrunch, 2023-11-25T09:32:47+00:00)
VCs fear that their portfolio companies might encounter a fate akin to that of Ant Group, whose colossal initial public offering was called off, and Didi, which
weathered an extensive data security probe that eventually led to its delisting from New York. With China tightening its grip on overseas IPOs, investors who
once relied on taking Chinese firms public in the U.S. are no longer assured of an exit channel.

In the meantime, Washington has stepped up restrictions on the flow of U.S. money into China amid an escalating tech war between the two superpowers. In August,
President Joe Biden signed an executive order barring U.S. investments in three strategically critical sectors in China — artificial intelligence, quantum
computing and semiconductors.

As USD funds in China await further clarity on the scope of the ban, they are practicing more discretion than ever before. They slow down capital deployment
even amidst a global AI fervor that has given rise to a parallel AI universe in China.
</item 61>

<item 62>
U.S.-China relations are now more about crisis prevention (Cnbc | World Business News Leader, 2023-11-13T23:46:00+00:00)
He added that "the two leaders may pledge to cooperate and coordinate on providing humanitarian aid to Gaza, ensure smooth passage of grain through the Black
Sea, and support postwar reconstruction in Gaza and Ukraine." The U.S. remains China's largest trading partner on a single-country basis. However, Shen pointed
out that trust between the U.S. and China is still quite low. "No one believes what [the other] says now," she said.

watch now

Paving the way

Goodwill efforts have increased in the weeks leading up to the planned summit on Wednesday local time between Biden and Xi in San Francisco, alongside the
Asia-Pacific Economic Cooperation meeting. For example, more direct flights between the U.S. and China are resuming from a low base. Chinese commodity importers
in October signed the first agreements since 2017 to buy U.S. agricultural products in bulk, according to a release from the U.S. embassy in Beijing.
</item 62>

<item 63>
Why Gogoro picked India as its new go-to market (TechCrunch, 2023-12-19T04:10:35+00:00)
But it’s really a chicken and egg [situation]. I need to prove that there is a platform that is ready before they actually can go in, come in and do that.”

Mimicking Taiwan model

Gogoro plans to simulate its Taiwan growth in India by launching 30 stations in Delhi by the first quarter of 2024. The company began its journey in Taipei with
the same number of stations but has since expanded to 12,500 stations that serve around 600,000 vehicles throughout Taiwan. It is open to making many more
investments in India to reach that level and even grow bigger over time.

“If you think about Pan India, we are talking about several billion dollars easily by 2030–2032,” Luke asserted.

He informed reporters at the launch that Gogoro’s battery-swapping system captures 93% of all electric vehicles in Taiwan — of which about 80% use its own
branded vehicles.
</item 63>

<item 64>
The world came tantalizingly close to a deal to phase out fossil fuels (The Verge, 2023-12-13T07:27:19+00:00)
Industry representatives for fossil fuels outnumbered delegations from every country present at the talks except the United Arab Emirates and Brazil. Al Jaber
even used his position as COP28 president to lobby for oil and gas deals with other governments, according to an investigation by the BBC and the Centre for
Climate Reporting.

Even so, there were hopeful signs last week when draft documents coming out of the conference included options to incorporate language that called on countries
to phase out fossil fuel use (there was also an option not to include such a clause). Then the Organization of the Petroleum Exporting Countries (OPEC) sent a
letter to its member states pressuring them to “proactively reject any text or formula that targets energy i.e. fossil fuels rather than emissions.”

Following the letter, language that had previously called on countries to phase out fossil fuels vanished from subsequent draft texts. Backlash was swift. “This
obsequious draft reads as if OPEC dictated it word for word,” former US vice president Al Gore posted on X on Monday.
</item 64>

<item 65>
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
</item 65>

<item 66>
U.S.-China relations are now more about crisis prevention (Cnbc | World Business News Leader, 2023-11-13T23:46:00+00:00)
"This translates into a stalemate—and, in fact, spiraling tensions—that go even further than the typical 'security dilemma,' in which each side takes steps to
defend itself which in turn generate insecurity for the other, who then responds in kind," the report said.

The immediate aftermath of the [Biden-Xi] meeting is likely to mark a cyclical high point for bilateral relations Gabriel Wildau Teneo

Sentiment began to improve over the summer after U.S. Secretary of State Antony Blinken finally made a high-stakes visit to Beijing in June, followed by visits
from several other senior officials. In early October, U.S. Senate Majority Leader Chuck Schumer and five other U.S. senators representing both the Republican
and Democratic parties had an 80-minute meeting with Chinese President Xi Jinping. But both sides are still waiting for more action. "The current trend in
China-U.S.
</item 66>

<item 67>
Biden’s AI EO hailed as broad, but not deep without legislation to match (TechCrunch, 2023-10-31T14:02:26+00:00)
The administration is moving in the right direction,” he wrote. “But today is just the beginning of a regulatory process that will be long and arduous–and
ultimately must require that the companies profiting from AI bear the burden of proving that their products are safe and effective, just as the manufacturers of
pharmaceuticals or industrial chemicals or airplanes must demonstrate that their products are safe and effective. Without fresh resources provided by Congress,
it’s not clear that the federal government has the resources to assess the vastly complicated training process or the adequacy of red-teaming and other
necessary testing.”

Sheila Gulati, co-founder of Tola Capital, said the EO showed a “clear intention to walk the line of promoting innovation while protecting citizens.”

“It is most essential that we don’t prevent agile innovation by startups. Putting AI explainability at the forefront, taking a risk-based approach with more
focus on areas where harm or bias could be at play, and bringing security and privacy to the center of focus are all sensible steps,” she told TechCrunch.
</item 67>

<item 68>
Consistent policy is key to unlocking the climate tech boom, but the UK’s U-turn isn’t helping (TechCrunch, 2023-10-13T17:00:20+00:00)
When British prime minister Rishi Sunak appeared in front of the hastily assembled press on September 20, the letter-crammed slogan on his lectern caused the
country to squint: “Long-term decisions for a brighter future,” it read.

We now know, of course, there was little in the speech that followed that brought hope. Certainly not concerning the technological fight for our future climate.

Not that long ago, the UK seemed a rather brighter beacon in the industrial transition toward reversing the global climate breakdown. The countrywide goals were
laid out. COP26 at least offered a forum and a spotlight. London has made strides in establishing itself as a hub for green tech startups. On the narrow but
viable path toward net zero, leaders were at least taking the right steps.

Then came the nadir of the last few weeks.
</item 68>

<item 69>
A scientist reckons with climate grief (Yahoo News, 2023-12-24T13:06:02+00:00)
Roosters crowed. A tear dripped down Ethan’s cheek.

“Let’s dedicate our work today to the Amazon,” Ethan said, outlining for the group how the work planned would sequester carbon and show people they could live
without fossil fuels and that they could take meaningful action against climate change, even as world governments failed them.

(Estimates of when the Amazon could “tip” and transition to savannah vary. Timothy Lenton, a University of Exeter professor who studies climate tipping points
and the Amazon’s resilience, said most estimates suggest the Amazon could cross a threshold as soon as 2 degrees C of warming.)

Life at the Possibility Alliance carried on. Will Foley, who hitchhiked from Florida to stay at the homestead, swung a scythe to clear brush. Frankie Williams
and Max Kurke, recent college graduates living at the alliance as summer apprentices, piled wood while wearing oversize sun hats. Ethan corralled goats for “mob
grazing,” a process he says helps sequester carbon.
</item 69>

<item 70>
Cruise hits the brakes on driverless, UAW makes progress and more EV backpedaling (TechCrunch, 2023-10-30T10:15:24+00:00)
The new round values the Bengaluru-headquartered electric vehicle startup at about $5.4 billion

Pony.ai, the Chinese autonomous vehicle startup, scored $100 million from Neom, Saudi Arabia’s futuristic city and development project. As part of the deal, a
joint venture will be established to develop, manufacture and deploy autonomous vehicles and smart infrastructure in Neom and key markets in the Middle East
North Africa region.

Neom also announced plans this week to set up a $10 billion joint venture with Danish freight forwarder DSV.

Stellantis made a €1.5 billion deal ($1.59 billion) to take a 20% stake in Chinese electric vehicle maker Zhejiang Leapmotor Technologies, just days after
ending manufacturing in the country. The deal includes the formation of Leapmotor International, a 51% to 49% Stellantis-led joint venture that has exclusive
rights for the export and sale, as well as manufacturing, of Leapmotor products outside China.
</item 70>

<item 71>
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
</item 71>

<item 72>
Japan’s prime minister Kishida says: ‘reassess our economy’ (Financial Times, 2023-10-01T23:01:09+00:00)
Throughout September, in Tokyo, New York, Hong Kong and London, the world’s biggest investment banks hosted a series of conferences for the world’s biggest
investors, all gravitating around the same theme: is Japan really back?

And, according to both the attendees and hosts of those events — which were run by JPMorgan, Goldman Sachs, Bank of America, Mizuho, BNP Paribas, and Jefferies
— the answer is now clearer than it has been in a very long time. Japan is back, but global investors may take a little more persuasion that it is truly back
for the duration.

So, this week, prime minister Fumio Kishida will make his strongest ever push for a bet on Asia’s biggest advanced economy — as BlackRock founder Larry Fink,
and other heads of global funds, gather in Tokyo for a series of events to attract investment.
</item 72>

<item 73>
Reliance Industries: With the stock having underperformed Nifty 50 in last three years, is it time to buy? (Business Line, 2023-12-09T13:15:42+00:00)
Adjusted for debt, its valuation is around $200 billion, which matches its current market cap. Adding value of E&P, and high potential for large-scale value
creation from green energy business, there is some money left on the table for long-term investors who can accumulate the stock on dips.

At a time when small and mid-cap stock valuations are trading at dizzying valuations, large caps like RIL may be safer bets for the long term.

Why Growth engines intact Valuation reasonable Potential value of green energy business not reflected
</item 73>

<item 74>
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
</item 74>

<item 75>
Reliance Industries: With the stock having underperformed Nifty 50 in last three years, is it time to buy? (Business Line, 2023-12-09T13:15:42+00:00)
RIL has an 83 per cent stake in it.

Reliance Jio, which is the other important segment of Reliance’s business, was valued at $63 billion back in 2020. Market assigned value is $80–90 billion range
- 10 to 11x one-year forward EBITDA, which is not expensive. RIL has 67 per cent stake in it.

Adding the value of RIL’s stake in the above businesses and around $75 billion (conservative and assumes no change in value in last 5 years) for its O2C
business, the enterprise value for Reliance works out to around $214 billion. This excludes value of its E&P business and its media businesses and some value in
its monetisable real estate. This also assigns zero value for its green energy business. RIL has net debt of around $15 billion. Adjusted for debt, its
valuation is around $200 billion, which matches its current market cap.
</item 75>

<item 76>
India to be one of world's fastest growing economies over next decade (Zee Business, 2023-10-14T12:17:33+00:00)
The rapidly growing Indian domestic consumer market as well as its large industrial sector have made India an increasingly important investment destination for
a wide range of multinationals in many sectors, including manufacturing, infrastructure and services, the report said.

The digital transformation of India that is currently underway is expected to accelerate the growth of e-commerce, changing the retail consumer market landscape
over the next decade. This is attracting leading global multinationals in technology and e-commerce to the Indian market.

By 2030, 1.1 billion people in India will have internet access, more than doubling from the estimated 500 million internet users in 2020. The rapid growth of
e-commerce and the shift to 4G and 5G smartphone technology will boost home-grown unicorns.

The large increase in FDI inflows to India that has been evident over the past five years is also continuing with strong momentum evident even during the
pandemic years of 2020-2022.
</item 76>

<item 77>
Biden’s AI EO hailed as broad, but not deep without legislation to match (TechCrunch, 2023-10-31T14:02:26+00:00)
The Biden administration announced the details of a long-awaited executive order on AI today, ahead of an international summit on AI safety being held in the
U.K. But as with all such orders, what the president can dictate without legislative support is limited, as numerous experts and stakeholders emphasized in
response.

The order comes as governments across the globe continue their attempts to address the opportunities and risks of AI, which has so far proved too fast a moving
target for regulators. Facing twin risks of premature action chilling innovation and dilatory action permitting abuse or exploitation, the U.S. and EU have
avoided the first but due to lengthy argument and drafting processes are rolling headlong toward the second.

Biden’s EO operates as a stopgap that props up the “voluntary” practices many companies are already choosing to implement. The limits on what a president can do
with a wave of their hand means it’s a lot of sharing results, developing best practices and providing clear guidance.
</item 77>

<item 78>
India to be one of world's fastest growing economies over next decade (Zee Business, 2023-10-14T12:17:33+00:00)
Emerging market economies with large volumes of USD denominated debt are especially vulnerable as they could be caught in a vicious circle of their external
debt (in local currency terms) ballooning due to strong DXY and their servicing ability being impaired by tepid economic activity owing to high rates. Even
advanced economies have felt the heat, and the ECB etc. have maintained a hawkish narrative, Jain said.

Another developing story seems to be the greenshoots of recovery in China backed by domestic consumption in the Golden week, and tourism related to the Asian
Games. For now, these seem to buttressed on stimulus and base effects as China is now fully open.

The long-term trajectory remains to be seen. In any case, for now this has provided a floor for commodity prices, especially base metals. Fickle commodity
prices will also be victims of fresh geopolitical tensions in West Asia, which has pushed up Brent crude. Food prices could also play truant with climate change
affecting cropping area worldwide: sugar and rice prices are booming, the note said.
</item 78>

<item 79>
EU lawmakers bag late night deal on ‘global first’ AI rules (TechCrunch, 2023-12-09T02:28:09+00:00)
“It is a full package. It is a complete deal. And this is why we spent so much time,” he intoned. “This is balancing user safety, innovation for startups, while
also respecting… our fundamental rights and our European values.”

Clear road ahead?

Despite the EU very visibly patting itself on the back tonight on securing a deal on ‘world-first’ AI rules, it’s not quite yet the end of the road for the
bloc’s lawmaking process as there are still some formal steps to go — not least the final text will face votes in the parliament and the Council to adopt it.
But given how much division and disagreement there has been over how (or even whether) to regulate AI the biggest obstacles have been dismantled with this
political deal and the path to passing the EU AI Act in the coming months looks clear.

The Commission is certainly projecting confidence.
</item 79>

<item 80>
Hitting the Books: We are the frogs in the boiling pot, it's time we started governing like it. (Engadget, 2023-10-01T14:30:34+00:00)
Authoritarians know this, and this is why they have troll farms that can manipulate the range of solutions and the sentiments about them.

The Internet as we experience it represents a central obstacle to climate action, through several mechanisms. Promotion of false information about climate
change is only one of them. There’s general political polarization, which inhibits the coalitions we need to build to realize clean energy, as well as creates
paralyzing infighting within the climate movement about strategies, which the platforms benefit from. There’s networked opposition to the infrastructure we need
for the energy transition. There’s the constant distraction from the climate crisis, in the form of the churning scandals of the day, in an attention economy
where all topics compete for mental energy. And there’s the drain of time and attention spent on these platforms rather than in real-world actions.

Any of these areas are worth spending time on, but this essay focuses on how the contemporary media ecology interferes with climate strategy and infrastructure
in particular.
</item 80>

<item 81>
Reliance Industries: With the stock having underperformed Nifty 50 in last three years, is it time to buy? (Business Line, 2023-12-09T13:15:42+00:00)
In fact, based on value assigned to this segment by analysts, its overall contribution to RIL’s valuation has not changed much from around the $75 billion it
was estimated to be valued at when stake sale talks with Saudi Aramco were ongoing in 2019. Scope for increase in value in the medium term can arise from the
company’s expansion in the petrochemicals business.

The E&P business is small relative to overall size of Reliance. Analyst estimates for its value accounts for less than 10 per cent of overall RIL value.

Next big thing

Historically any business that RIL has put its weight behind has ended up being one of the largest players in the field and also managed to create a lot of
shareholder wealth.

On these lines, RIL has identified green energy as its next growth opportunity.
</item 81>

<item 82>
When do the clocks change in 2023? (The Independent - Life and Style, 2023-10-24T05:50:17+00:00)
Many people are concerned about spiking energy bills this winter (Getty/iStock)

During winter, evening energy demand peaks between 5pm and 7pm, with UK households potentially facing three-hour power cuts this winter, the National Grid has
warned, due to a shortage of gas.

“We are no longer in an energy crisis in Europe but an energy war and, dependent on weather conditions this winter, it is very likely we may need to start
rationing energy very seriously to avoid bigger energy issues in December and January when gas reserves start to run low,” adds Professor Foley.

“There is no doubt that by foregoing the DST in winter we would save a lot of energy, reduce our bills and carbon emissions during this energy war, especially
during a cost of living crisis.”

Fewer road accidents

The Royal Society for the Prevention of Accidents (RoSPA) has called for the abolition of DST, arguing that turning the clocks back increases the risk of road
accidents, due to more people driving during darker winter months.
</item 82>

<item 83>
NTPC: Why investors can accumulate this stock (Business Line, 2023-11-11T16:26:58+00:00)
Growth triggers in place

NTPC plans to have 130 GW of installed power generation capacity comprising 60 GW of renewable energy from the current level of 3.3 GW. While this is quite a
long-term target, in the near term, NTPC plans to add 15-16 GW of renewable energy by FY26. Currently, around 7.7 GW of RE capacity is under construction and 11
GW under different stages. Further, as all-time high peak power demand makes the case for having thermal-based capacity as an energy security, NTPC plans to add
10-11 GW of thermal-based capacity by FY26. The target for the same has been raised from 7 GW earlier. This will imply capacity growth during FY23-26 to the
tune of 10-11 per cent CAGR from the current levels.

The management has given the guidance of capex to the tune of around ₹28,373 crore for FY24.
</item 83>

<item 84>
Japan’s prime minister Kishida says: ‘reassess our economy’ (Financial Times, 2023-10-01T23:01:09+00:00)
“So people looking at the region are finding Japan incrementally more attractive. I’ve never seen such a consensus around what needs to be done for Japanese
companies to improve capital efficiency and returns on capital,” he adds.

Efforts by Japanese businesses to demonstrate better governance are aided by government initiatives to make Tokyo more attractive for foreign asset managers.
Kishida has promised major reform of the country’s $5tn asset management industry, which would ease regulations that had made it difficult for foreign and new
players to enter.

The government plans to expand the Nippon Individual Savings Account (Nisa) tax-free investment scheme from next year in a bid to unlock $14tn in household
financial assets that has long sat in cash and bank deposits.

“This is completely different from before,” says Stefanie Drews, president of Nikko Asset Management. “In the past, allocation to Japan had been tactical but
this time it is strategic and that is why it is much more meaningful.”
</item 84>

<item 85>
NTPC: Why investors can accumulate this stock (Business Line, 2023-11-11T16:26:58+00:00)
During FY23, the company’s revenue increased by around 32 per cent. While there was flattish growth in PAT during the period on account of increase in fuel
cost, the same grew nearly 30 per cent YoY in H1FY24. NTPC is now trading at a one-year forward P/E of around 11 times, which is around 35 per cent higher than
its historical five-year average P/E of around 8.2 times.

The re-rating in the stock has happened mainly due to company-specific and industry-level structural positives (which justify current premium to historical
average) and the company’s aggressive capacity addition plans. We maintain our postive stance on NTPC and investors can continue to accumulate the stock on
account of growth plans in place, along with the strong revenue and earnings visibility due to assured return model. Further, it is offering a decent dividend
yield of around 3 per cent.

Business

NTPC earns majority of revenue from sale of power generated from thermal-based generating stations.
</item 85>

<item 86>
NTPC: Why investors can accumulate this stock (Business Line, 2023-11-11T16:26:58+00:00)
NTPC has assured coal supply, given its long-term fuel supply agreements (FSAs) with Coal India Limited (CIL) and Singareni Collieries Company Limited (SCCL)
for supply of coal for 20 years for total Annual Contracted Quantity (ACQ) of 183 MTPA. Further, the company has captive coal mining with capacity of 71 MMT.

Recent performance

During H1FY24, the company reported PAF (plant availability factor) in its coal-based generation stations to the tune of 93.32 per cent as against 92.05 per
cent in H1FY23. Further, PLF (Plant Load Factor) i.e. capacity utilisation for the period has been 76.62 per cent against 77.27 per cent in the last year and
national average of 68.75 per cent. The company reported a YoY increase in generation of around 4 per cent, reaching 212 billion units (BUs) in H1FY24.
</item 86>

<item 87>
EU lawmakers bag late night deal on ‘global first’ AI rules (TechCrunch, 2023-12-09T02:28:09+00:00)
However, as Mistral is currently still in an R&D and pre-training phase for their models, she said they would be excluded from even the low tier compliance
requirements.

This report was updated to include the response from the French digital ministry; link to the Council’s PR; and with additional details from the presser —
including remarks about how the law might apply to Mistral. We also added details on civil society’s response
</item 87>

<item 88>
Strategizing for sustainable development (Business World, 2023-11-05T11:26:10+00:00)
The National Government plans to raise more revenue to finance the country’s socio-economic needs, largely through a progressive and simplified tax system, more
efficient and effective tax collection measures through digitalization and, to some extent, from policy measures such as value-added tax on digital service
providers and excise tax on sweetened beverages and junk food.

Achieving fiscal stability presupposes the sustainability of fiscal policy, and fiscal stability helps “crowd in” private investment.

PRICE STABILITY AND INFLATION

In his second State of the Nation Address (SONA), President Ferdinand Marcos, Jr. singled out inflation as the country’s most pressing problem. In the first
nine months of 2023, inflation averaged 6.6% — far above the upper end of the target range of 2-4% set by the BSP. If left unchecked, inflation could undermine
growth. Not only does this increase costs to organizations, but it also sets in motion second-round effects as workers start demanding higher wages,
consequently increasing business costs and discouraging investments.
</item 88>

<item 89>
Consistent policy is key to unlocking the climate tech boom, but the UK’s U-turn isn’t helping (TechCrunch, 2023-10-13T17:00:20+00:00)
For entrepreneurs, innovators and businesses to thrive and unlock the economic potential that comes from creating new industries, we need a consistent approach
from the government.

I care about this because, as Americans who chose to build a biocatalyst engineering company here in the U.K., we’re acutely aware of the impact such a reversal
of policy has on every stage of our sector’s existence. All major technological innovation ultimately comes from government support at the very beginning. We
wouldn’t have affordable solar panels, microchips, mobile phones or the internet without government funding, government subsidies, government encouragement and
government infrastructure. You can’t scale technology that is going to make a considerable impact without upfront capital to match.

In January of this year, Chancellor Jeremy Hunt unveiled a long-term vision to grow the economy, saying, “I want the world’s tech entrepreneurs, life science
innovators and clean energy companies to come to the U.K. because it offers the best possible place to make their vision happen.”
</item 89>

<item 90>
India to be one of world's fastest growing economies over next decade (Zee Business, 2023-10-14T12:17:33+00:00)
The acceleration of foreign direct investment inflows into India over the past decade reflects the favourable long-term growth outlook for the Indian economy,
helped by a youthful demographic profile and rapidly rising urban household incomes.

India's nominal GDP measured in USD terms is forecast to rise from $3.5 trillion in 2022 to $7.3 trillion by 2030. This rapid pace of economic expansion would
result in the size of the Indian GDP exceeding the Japanese GDP by 2030, making India the second largest economy in the Asia-Pacific region.

By 2022, the size of the Indian GDP had already become larger than the GDP of the UK and also France. By 2030, India's GDP is also forecast to surpass Germany,
the research said.

The long-term outlook for the Indian economy is supported by a number of key growth drivers. An important positive factor for India is its large and
fast-growing middle class, which is helping to drive consumer spending.
</item 90>

<item 91>
The world came tantalizingly close to a deal to phase out fossil fuels (The Verge, 2023-12-13T07:27:19+00:00)
Clean energy on the rise

Even though the lack of a clear plan to phase out fossil fuels is a blow to climate action, this isn’t exactly a zero sum game. Solar and wind power are already
cheaper alternatives to coal, oil, and gas in most of the world when it comes to meeting new electricity demand. Nearly all of the world’s new electricity
supply over the next few years is expected to come from renewable and nuclear energy, according to the International Energy Agency. The agency, which was
initially founded to safeguard the world’s fuel supply after the 1970s oil crisis, called a global transition to clean energy “unstoppable” earlier this year
and forecast that demand for coal, oil, and gas would peak this decade.

When it comes down to it, getting cleaner sources of energy online looks inevitable at this point. There were some notable new commitments on the clean energy
front in the final texts coming out of COP28, too.
</item 91>

<item 92>
Why Gogoro picked India as its new go-to market (TechCrunch, 2023-12-19T04:10:35+00:00)
By providing its technology to vehicle manufacturers, Gogoro can tap into this need and increase its battery-swapping service revenues.

A recent report jointly created by Bain & Company and Blume Ventures forecast that electric two-wheelers without batteries can reduce the upfront cost of
vehicles by 40% to 50%, attracting price-sensitive Indian customers. However, it also warned that building a battery-swapping ecosystem in India will be
challenging in the near term and suggested maintaining a battery-swapping inventory for top SKUs across manufacturers, identifying customer segments to target,
and establishing “walled-garden” partnerships to support swappable-battery systems.

An investor told TechCrunch that to really succeed, the market needs interoperability and standardization in battery swapping, similar to how we have USB-C in
phones nowadays. But for Gogoro, it is just a start to explore how big of a dent it can make in the overall EV market with its available battery-swapping
solution.

“I got an entire ecosystem I need to bring in.
</item 92>

<item 93>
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
</item 93>

<item 94>
India to be one of world's fastest growing economies over next decade (Zee Business, 2023-10-14T12:17:33+00:00)
Gross direct tax revenue experienced a substantial increase of 18 per cent y/y up to October 9, allaying concerns of fiscal slippage, the note said.
</item 94>

<item 95>
Trump and the GOP are trying to drive a wedge between autoworkers and EVs (The Verge, 2023-09-28T16:37:13+00:00)
Workers may agree with Trump that EVs are too expensive or that the charging infrastructure isn’t up to snuff, but they also don’t want to see it stopped dead
in its tracks. They also have concerns about Biden’s efforts to accelerate EV production by providing incentives to automakers to retrofit factories and to car
buyers through generous tax credits.

“We’ve got a lot of people that are frustrated, just with all of them,” Aaron Westaway, a UAW member from outside Detroit, told E&E News. “Nobody’s happy with
Trump, nobody’s happy with Biden.”

The concerns among union workers reflect the attitudes of most Americans, writ large. According to Pew Research, 50 percent of US adults say they are unlikely
to buy an EV, while 38 percent said they were likely to consider a battery-powered vehicle. Concerns about charging and range are at the top of the list. But
environmental concerns also rank high, with many people saying they would consider an EV as a way to reduce carbon emissions.
</item 95>

<item 96>
The world came tantalizingly close to a deal to phase out fossil fuels (The Verge, 2023-12-13T07:27:19+00:00)
A landmark United Nations-backed climate report in 2018 found that countries need to cut their emissions nearly in half by 2030 to meet goals set in the Paris
climate accord.

The final text also calls on countries to work toward “accelerating efforts towards the phase-down of unabated coal power.” To be clear, every word in that
phrase is pretty dirty. Coal of course is the most polluting fossil fuel, one reason why it’s hard to ignore in a climate agreement. But a commitment to phase
down its use is decidedly weaker than one to phase it out. It mirrors language in a recent letter addressed to participating governments from COP28 president
Sultan Ahmed Al Jaber — who also happens to be the CEO of the Abu Dhabi National Oil Company.

The UN’s decision to hold the summit in the United Arab Emirates, a major oil and gas producer, wound up giving the fossil fuel industry unprecedented access.
There were more fossil fuel lobbyists in Dubai than at any climate conference in the 28 years the United Nations has convened it.
</item 96>

<item 97>
ASX rises after Wall Street gains on rate optimism; Oil drops (The Sydney Morning Herald, 2023-10-10T23:50:33+00:00)
Energy was among the laggards after its more than 3 per cent rally on Monday. A measure of US-listed Chinese shares added 3 per cent amid reports that the Asian
nation is considering new economic stimulus. “Policymakers have begun to acknowledge a lesser need for further policy action given financial conditions have
tightened considerably after the recent surge in Treasury yields,” said Ben Jeffery at BMO Capital Markets. “This acknowledgment may have reduced angst around
the need for additional rate increases.” Loading Investors will be watching for any hints in the September Fed meeting minutes due on Wednesday that would
suggest the Fed may not follow through with the last rise indicated in its economic projections, according to Anna Wong at Bloomberg Economics. Two critical
coming indicators for the US economy — Thursday’s consumer price index and Friday’s University of Michigan consumer-sentiment survey — may give a more
definitive read, she noted.
</item 97>

<item 98>
Hitting the Books: We are the frogs in the boiling pot, it's time we started governing like it. (Engadget, 2023-10-01T14:30:34+00:00)
What comes to mind? If you recombine the familiar characters from these stories, perhaps it looks like climate activists using the capabilities of the Internet
to further both networked protest and energy democracy. In particular, advocacy for a version of “energy democracy” that looks like wind, water, and solar;
decentralized systems; and local community control of energy.

In this essay, I would like to suggest that this is not actually where the three forces of rising authoritarianism x climate change x tech platforms domination
leads. Rather, the political economy of online media has boxed us into a social landscape wherein both the political consensus and the infrastructure we need
for the energy transition is impossible to build. The current configuration of the Internet is a key obstacle to climate action.

The possibilities of climate action exist within a media ecosystem that has monetized our attention and that profits from our hate and division. Algorithms that
reap advertising profits from maximizing time-on-site have figured out that what keeps us clicking is anger.
</item 98>

<item 99>
NTPC: Why investors can accumulate this stock (Business Line, 2023-11-11T16:26:58+00:00)
The Power Ministry has scheduled tenders of around 50 GW annually of renewable energy for the next five years, to achieve the target of 500 GW of non-fossil
fuel capacity. Alongside the government’s thrust on ramping up renewable energy capacity, building incremental thermal capacity has also been a priority. This
is because energy security has become an important issue with consistent increase in demand in recent years; power demand is now at all-time high/peak levels.

PSU thermal major NTPC appears to be well-placed to capture both themes — energy transition and energy security.

Since our accumulate rating on NTPC in bl.portfolio dated August 13, 2023, the stock has gained around 48 per cent. This has been majorly on account of growth
in earnings as well as re-rating in the stock from the trailing P/E of around 10 times then, to 12 times now. During FY23, the company’s revenue increased by
around 32 per cent.
</item 99>

<item 100>
Hitting the Books: We are the frogs in the boiling pot, it's time we started governing like it. (Engadget, 2023-10-01T14:30:34+00:00)
Published by MIT Press. Copyright © 2023. All rights reserved.

Burning hills and glowing red skies, stone-dry riverbeds, expanses of brown water engulfing tiny human rooftops. This is the setting for the twenty-first
century. What is the plot? For many of us working on climate and energy, the story of this century is about making the energy transition happen. This is when we
completely transform both energy and land use in order to avoid the most devastating impacts of climate change — or fail to.

Confronting authoritarianism is even more urgent. About four billion people, or 54 percent of the world, in ninety-five countries, live under tyranny in fully
authoritarian or competitive authoritarian regimes. The twenty-first century is also about the struggle against new and rising forms of authoritarianism.
</item 100>
=== END ITEM id=2ae055c2a7b18384 ===
