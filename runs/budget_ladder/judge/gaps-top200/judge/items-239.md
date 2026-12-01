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

=== ITEM id=319666a620796fe2 ===
Gold sentences and facts:
Sentence 0: Another user said that no one can carry out such a major attack against Israel without intelligence support.
  Fact 0.0: Another user said that no one can carry out such a major attack against Israel without intelligence support.
Sentence 1: The understandings that Israel reached with Hamas in 2012 were made "to stop the fighting", Ortal says, and to get life back to normal as quickly as possible.
  Fact 1.0: Ortal says the understandings that Israel reached with Hamas in 2012 were made "to stop the fighting".
  Fact 1.1: Ortal says the understandings that Israel reached with Hamas in 2012 were made to get life back to normal as quickly as possible.

Retrieved items:
<item 1>
Israel's prince of public diplomacy (Globes English | Israel Business Arena, 2023-12-03T12:50:26+00:00)
At the same time his look of astonishment and raised eyebrows have become a popular meme and WhatsApp sticker. "If you would have told me several weeks ago that
people would make memes of my face I wouldn't have believed it. But joking aside, we are here to explain the story of Israel abroad, if along the way there are
amusing moments that allow people to enjoy a funny moment amid all the darkness and gloom we are experiencing, then let the joke be on me."

Are you are asked many questions that smack of antisemitism, or lack of understanding and support for Israel's position?

How long have you got? I was asked by the BBC in a radio interview whether there is CCTV evidence that the hostages are in Shifa Hospital and what medical
treatment were they receiving. I was asked by Sky News about why Yahya Sinwar was releasing hostages, even though Israel is bombing Gaza and I had to explain
that it was because Israel is bombing Gaza.
</item 1>

<item 2>
Israel's defense undone by reliance on technology (Globes English | Israel Business Arena, 2023-11-05T13:35:33+00:00)
A comprehensive study conducted on intelligence failures in the national arena, from the fall of the Iron Curtain in 1989 to 2010, showed no improvement in
providing or thwarting warnings about strategic surprises, even if the means of gathering information had improved. Four years after signing the study, former
US President Barack Obama admitted that US intelligence had not correctly assessed the severity of the threat of large parts of Iraq and Syria being occupied by
ISIS.

"No matter how technologically advanced your army or how effective your intelligence gathering system, identifying strategic surprises is a human process that
depends on analyzing what is called, in the intelligence community, 'weak signals,'" Barnea says. "These are pieces of relevant information that have been
conveyed to the organization, but because they are low-key, or because of the information overload around them, the organization fails to identify and interpret
them correctly."
</item 2>

<item 3>
&#039;Massive intel failure by Mossad&#039;: Hamas&#039; surprise attack on Israel shocks internet (Business Today | Latest Stock Market And Economy News India,
2023-10-07T15:37:43+00:00)
He said the IDF lost an army base, a general was captured right out of his house. "Invincible "Merkava MK4 MBT's captured, and destroyed...what is wrong with
the Israeli security and defence forces? And (what) MOSSAD did?"

Dr Jaswant Gandhi, a professor of management, said that attack on Israel was a "great Mossad failure". He said India had to learn a lot and keep all
intelligence agencies duly greased and internecine conflict-proof. "Israel_under_attack Great #Mossad failure. GoI has to learn a lot and keep all Intelligence
Agencies duly greased and internecine conflict-proof. BHARAT is not immune to #terrorism and internal enemies," he wrote on X.

#Israel_under_attack Great #Mossad failure. GoI has to learn a lot and keep all Intelligence Agencies duly greased and internecine conflict proof.
</item 3>

<item 4>
Palestine’s growing tech industry has been literally blown apart by Israel’s war on Hamas (TechCrunch, 2023-10-14T07:46:27+00:00)
Palestine’s growing tech industry has been literally blown apart by the war between Israel and Hamas

Gaza, despite being one of the most economically challenged regions in the world, has ironically always been a tech hub — not only for Palestine and
Palestinians, but also for the world: International companies have, for many years, sought out a presence there to collaborate with talented tech freelancers
and the startups that gradually emerged from the region. For example, according to sources who helped build those bridges, Nvidia, famed for its role in the new
AI boom, has been working with at least 100 engineers from the region for years. (Tragically, the initiative to employ Palestinians in this outsourcing was that
of Mellanox founder Eyal Waldman, whose daughter was brutally murdered in the attacks by Hamas).

Since at least 2008, TechCrunch been covering technology companies out of Palestine, some serving their direct audience, some serving the tech world
internationally.
</item 4>

<item 5>
&#039;Massive intel failure by Mossad&#039;: Hamas&#039; surprise attack on Israel shocks internet (Business Today | Latest Stock Market And Economy News India,
2023-10-07T15:37:43+00:00)
BHARAT is not immune to #terrorism and internal enemies @HMOIndia @PMOIndia @AmitShah — Dr. Jaswant Gandhi 🇮🇳 (@JaswantDr) October 7, 2023

However, some speculated that Mossad knew what was going to happen but let Hamas make a mistake so that Israel could launch a ferocious attack on it. "Mossad
was not so ignorant that it did not know about this #attack. Israel wanted to invade Palestine, but they had no excuse, stupid #Hamas gave them the reason.
Hamas is an excuse, new lands are wonderful," a user said.

#Mossad was not so ignorant that it did not know about this #attack. Israel wanted to invade Palestine, they had no excuse, stupid #Hamas gave them the reason.
Hamas is an excuse, new lands are wonderful
</item 5>

<item 6>
EU fires urgent warning at Elon Musk’s X over illegal content and disinformation following Hamas attacks (TechCrunch, 2023-10-10T23:47:38+00:00)
In another recent tweet-response Musk can also be seen chipping into another conversation in which an X user has commented on a screengrab of an apparent
exchange of threats between Iran’s supreme leader, Ayatollah Khamenei, and an official Israeli government account in relation to the war — with Musk writing:
“Amazing to see this exchange!”

The irony here is Musk’s destruction of Twitter’s legacy verification of notable accounts means you can’t, at a glance, be sure if the exchange really happened.
</item 6>

<item 7>
Israel thwarts Hamas on the financial battlefield (Globes English | Israel Business Arena, 2023-11-19T19:05:30+00:00)
"Discussions with countries around the world and immediate deterrence are not long-term solutions. Stopping the funds from Iran should be carried out at the
international level through FATF, through OFAC sanctions, through sanctions from the entire world. In the end, the solution to Iranian financing are global
sanctions. It’s not something that one country can prevent. The bottom line is that without money there is no terrorism, and no matter how hard they try to
decapitate the terrorist organizations, as long as they have economic oxygen, as long as the countries of the world do not fight terror financing properly,
these organizations will continue to breathe."

Published by Globes, Israel business news - en.globes.co.il - on November 19, 2023.

© Copyright of Globes Publisher Itonut (1983) Ltd., 2023.
</item 7>

<item 8>
WebSummit derailed by founder’s public fight with those supporting Israel in Hamas conflict (TechCrunch, 2023-10-16T21:14:56+00:00)
Web Summit, the big tech conference brand that runs events in several cities and whose 70,000 person flagship event in Lisbon is taking place next month, is
running into a wall — a wall of outrage. Founders, investors and others from the technology community in Israel have gone ballistic over comments made by the
founder and figurehead of Web Summit, Paddy Cosgrave, related to the fighting underway across Israel and Gaza, specifically his criticism of Israel’s
retaliatory actions.

Now, the anger with Cosgrave has gone viral, and today it looked like it was about to overrun promotion efforts for Web Summit.

The situation also highlights how Israel’s tech industry, the country’s most valuable and arguably best-known export, built on business development and
relationships, has been willing to cut those ties in the battle of public opinion in this most polarizing of conflicts.

“Here in Israel, we’re basically now in rage mode after the first week of shock and awe,” one tech source told TechCrunch.
</item 8>

<item 9>
Israel’s startup ecosystem: down but not out (TechCrunch, 2023-10-13T19:10:07+00:00)
He points out that several of his employees have been called to active duty, but those who weren’t are beginning to concentrate on work again in spite of the
circumstances.

Shuly Galili, founding partner at venture capital firm UpWest, says the situation is complex, but companies are doing their best to navigate the challenges of
operating in war conditions. “People are being called up,” she said, adding that there are some startup denizens, who are in the U.S. and are looking to get
back and serve, but responses to the war extend beyond military service. “At this point many who are not called to serve are volunteering to provide equipment,
medical supplies and food. Many technical developers are building tech to manage logistics and help communities deal with the aftermath of the situation,” she
added.

“The call for reserve duty has affected a notable percentage of our workforce. I’d estimate that at least 10% of our citizens have either enlisted or
volunteered for the army,” said Kfir ben Shooshan, founder and chairman of scooter startup Inokim.
</item 9>

<item 10>
Israel’s startup ecosystem: down but not out (TechCrunch, 2023-10-13T19:10:07+00:00)
Technology is, without question, a giant part of Israel’s economy. In 2022, it contributed more than 18% of the country’s GDP, the most of any single sector,
according to the latest annual report from the Israel Innovation Authority.

A total of 14% of Israeli citizens work in high tech, which in a country of just 9.2 million people works out to about 1.3 million. The active number of
startups in the country is 9,000 (third-highest in the world after the Bay Area and NYC) and these startups have collectively, in the last five years, brought
$95 billion into the country by way of venture capital.

Combining the business development of startups with larger tech companies in the country — Intel, Microsoft, Nvidia, Google and many others have operations in
Israel — they collectively exported $71 billion last year, 48.3% of the total amount exported across all industries.
</item 10>

<item 11>
EU fires urgent warning at Elon Musk’s X over illegal content and disinformation following Hamas attacks (TechCrunch, 2023-10-10T23:47:38+00:00)
Urgent letter to @elonmusk on #DSA obligations ⤵️ pic.twitter.com/avMm1LHq54 — Thierry Breton (@ThierryBreton) October 10, 2023

Graphic videos apparently showing terrorist attacks on civilians have been circulating on X since Saturday, along with other content, including some posts that
purport to show footage from the attacks inside Israel or Israel’s subsequent retaliation on targets in the Gaza Strip but which fact-checkers have identified
as false.

The Hamas attacks on Israeli civilians and tourists, which took place after militants inside Gaza managed to get past border fences and mount a series of
surprise attacks, have been followed by Israel’s prime minister declaring “we are at war” and its military retaliating by firing scores of missiles into the
Gaza Strip.
</item 11>

<item 12>
Meta says it’s prioritizing livestreaming checks during Israel-Hamas war (TechCrunch, 2023-10-13T12:43:45+00:00)
“We’re also aware of Hamas’ threats to broadcast footage of the hostages and we’re taking these threats extremely seriously. Our teams are monitoring this
closely, and would swiftly remove any such content (and the accounts behind it), banking the content in our systems to prevent copies being re-shared,” it
added.

Other steps taken by Meta to respond to the situation in Israel and Gaza include making it less likely that its systems will actively recommend potentially
violating or borderline content and to reduce the visibility of potentially offensive comments; and applying hashtag blocking to render certain terms related to
the conflict non-searchable on its platforms. Its blog post does not specify which hashtags Meta is blocking in relation to the Israel-Hamas war.

Meta’s blog post also says it established a special operations center staffed with experts, including Arabic and Hebrew speakers, to dial up its ability to
quickly respond to content report.

It also says it’s taking feedback from local partners (such as NGOs) on emerging risks — and claiming to be “moving quickly to address them”.
</item 12>

<item 13>
Israel thwarts Hamas on the financial battlefield (Globes English | Israel Business Arena, 2023-11-19T19:05:30+00:00)
It’s also possible to make bank transfers to Judea and Samaria, and the fundraising activity hasn't stopped, because while the fighting is going on, they’re
continuing to fill their reserves for ‘the day after’ [the war]. We realize they’re raising funds for their continued operations. Hamas is taking advantage of
the current sympathy for the Gazans’ situation, and is using online platforms, both of organizations whose business is crowdfunding, and also through the
creation of fictitious projects to raise funds: throw-pillows, jewelry and whatnot, and more."

All this happens openly, for all to see, in Europe, and other places around the world. "Hamas and Islamic Jihad carry out recruitment operations under the guise
of humanitarian aid campaigns, and use Telegram, Twitter, Facebook, Instagram and TikTok to disseminate their announcements. The facade is always supporting
humanitarian goals, but in practice it's about channels for funding individuals and entities connected directly to Hamas or Islamic Jihad."
</item 13>

<item 14>
Check Point sees 'fantastic' year ahead even as rival report disappointing billings (Seeking Alpha, 2023-11-18T13:56:00+00:00)
According to McKinsey, companies that improved women’s representation outperformed their industry from 2019 to 2022 when compared to other companies with data
from the same time period.

“When there is gender parity of the board, that company tends to perform higher than the average,” she said. The question is “why is it the best kept secret and
why aren’t organizations responding to this faster and better?”

War

Like many companies in Israel, Tel Aviv-based Check Point (CHKP) has been impacted by the war, as Hollenbeck said some of its employees have been killed and
others have been called to serve.

However, she stressed operations are normal and business is continuing as usual. Check Point (CHK) has levels of redundancy around the world and research and
development happening in several locations, she said.

In addition, the company’s supply chain is 100% outside of Israel and tech support centers and data centers are found around the world.
</item 14>

<item 15>
People are turning to Snap Map for firsthand perspectives from Gaza (TechCrunch, 2023-11-03T17:24:18+00:00)
Users can still use navigational features to get around, but aren’t able to see real-time traffic data, according to Bloomberg, because live updates could
reveal the Israeli military’s movements. The Hill reports that Apple Maps took similar action in compliance with the IDF’s request.

The company isn’t indifferent to geopolitical conflict, however. Last year, Snap disabled its heat map in Ukraine as a “safety precaution,” The Verge said, to
prevent Russia from tracking civilian evacuations. Instead, Snap displayed a “curated feed” of public Stories.

A spokesperson for Snap told TechCrunch that Snap Map will stay live to allow users to continue sharing their experiences during the crisis, and that the
company is monitoring hot spots for content that may spread misinformation or incite violence. Snap will “closely assess” if it needs to take additional action.

The spokesperson also acknowledged that Snap Map is a crucial resource for “authentic user-generated content” from perspectives that may not be reflected by
traditional news outlets.
</item 15>

<item 16>
Israel thwarts Hamas on the financial battlefield (Globes English | Israel Business Arena, 2023-11-19T19:05:30+00:00)
Another affair that was uncovered, combined trade and hawala. Hamas funds originating in Iran, which were transferred in cash to money changers in Turkey for
transfer to Gaza. At the same time Hamed al-Khachari, a Gazan money changer who worked for Hamas (who was assassinated by Israel in 2019), located Gazan
merchants who imported goods from Turkish companies and owned payment on the goods. They paid cash to Khachari, who transferred the money to Hamas in Gaza.
Meanwhile, the money changers in Turkey received funds from Hamas abroad that were used to pay the Turkish companies.

Hamas is already preparing for "the day after"

Although it has been almost impossible to transfer money and goods to Gaza since October 7, with hawala shuttered, and no trade, Hamas continues to raise funds.
"The situation in Gaza is known, and nothing can be brought in, but fundraising activity continues in Judea and Samaria.
</item 16>

<item 17>
WebSummit derailed by founder’s public fight with those supporting Israel in Hamas conflict (TechCrunch, 2023-10-16T21:14:56+00:00)
“We ain’t got time to f_ck around with anyone remotely suggesting Israel needs to sit it out and not put an end to Hamas.”

It all started the day that Hamas busted through Israel’s walls and rampaged through villages and a music festival on a murdering and pillaging spree, killing
1,400 people, mostly civilians. Hamas, the ruling party in the Palestinian territory, is considered a terrorist organization by the U.K., U.S. and other
countries; they also took 199 hostages back into Gaza.

On that day, Cosgrave was in Doha, Qatar, the city where Web Summit will be holding its newest event in four months’ time. As some were taking to social media
to express shock, or sympathy, or in some cases, advocating for restraint, some took more critical stances. Cosgrave, for his part, posted data on X of the
human cost of the Israel-Palestine conflict between 2008 and 2023. It omitted the events (and casualties) of the weekend.
</item 17>

<item 18>
Dissecting impact of Israel-Hamas conflict on markets  (Business Line, 2023-10-14T15:20:36+00:00)
But a spread of the crisis to the whole Middle East can risk trade through this route, which accounts for 20 per cent of global oil trade passage. If Iran is
embroiled into this conflict, then trade with landlocked Central Asia, which is a big agricultural producer, raw materials and minerals like copper, cotton,
uranium, gold, natural gas, gets disrupted. Central Asia also hosts a network of road, rail, and air routes that link China, Europe, and South Asia.

Impact on Indian markets

In the above scenario, supply disruption will lead to higher inflation and central bankers will have to adjust their policies and hold rates higher for longer
than anticipated. We may witness a scenario where rates are held higher till the year 2025. Higher crude oil bill and higher global rates will prompt the RBI to
also remain hawkish in its approach with regards to rates and liquidity measures. EBITDA margins of India Inc. may again get impacted on account of higher input
costs and higher freight and fuel costs.
</item 18>

<item 19>
Israel's defense undone by reliance on technology (Globes English | Israel Business Arena, 2023-11-05T13:35:33+00:00)
Therefore, such systems always need what’s known as 'redundancy', i.e. backup systems, to make sure there isn’t a single point of vulnerability through which
everything could collapse. The Air Force, for example, has several different models of aircraft just for this. Every plane also has several systems to back it
up."

The Iron Dome paradox

Perhaps more than anything else, the Iron Dome system is representative as the technological response to the threat from Gaza. Matania explains, "The Iron Dome
was built with the strategic vision of giving decision-makers breathing room, to allow them not to react immediately to the rockets, but to have the flexibility
to react at the right time, and in the right place, in a range of ways. But some say its success was paradoxical. Iron Dome was so successful it not only
supported the decision-making process but fundamentally changed it.
</item 19>

<item 20>
After warning, the EU opens investigation into X over alleged disinformation (TechCrunch, 2023-10-13T00:38:56+00:00)
In response to the EU’s warning earlier this week, X CEO Linda Yaccarino released a letter saying that a leadership group had been convened to consider X’s
response and “tens of thousands” of pieces of content had been removed, along with “thousands” of posts and “hundreds” of accounts linked to terrorist groups,
violence or extremism.

She also said the company formerly known as Twitter is responding to law enforcement requests but claimed it had not received any requests from Europol at the
time.

Today @lindayaX responded to @ThierryBreton’s letter detailing our work in response to the terrorist attack on Israel. pic.twitter.com/yZtaOVGpHG — Global
Government Affairs (@GlobalAffairs) October 12, 2023

In further remarks via X’s safety account, the company reported that there had been more than 50 million posts globally over the past two days that referenced
the weekend’s terrorist attack, underlining the scope of content generated.
</item 20>

<item 21>
Israeli girl spends 9th birthday in 'tunnels of Gaza,' with 'no friends, 'no light,' says distraught father (FOX News - Lifestyle, 2023-11-17T09:00:48+00:00)
And then it was just too much. I couldn't watch it anymore. I don't watch the news. I don't watch these videos."

He’s also been homeless since Be’eri was savaged.

"I'm a refugee," he said. "I have no home to go back to."

The community "lost 112 murdered and so many, many more kidnapped" among a population of about 1,200.

"Your whole community was devastated. Yeah, we’re all refugees," he said. "We’re all living in various hotels all over the country."

Yehudit Weiss was one of the residents of Be’eri taken hostage on Oct. 7. Israeli Defense Forces reported on Thursday that they found her body in a building
adjacent to the Al-Shifa Hospital in Gaza, which Israel says Hamas had been using as a headquarters.
</item 21>

<item 22>
ASX rises after Wall Street gains on rate optimism; Oil drops (The Sydney Morning Herald, 2023-10-10T23:50:33+00:00)
“Everybody has one eye on the Middle East conflict and one eye on what’s happening with bond yields. The decline in bond yields is the key driver today,” said
John Praveen, managing director & co-chief investment officer at Paleo Leon. Loading While the Fed’s dovish comments were helping stocks on Tuesday and
investors were being sanguine about the Middle East, Praveen said that view could change if, for example, the fighting spread to other countries in the region.
“If tensions escalate bond yields might decline further because they’re a safe haven, but equities would sell off in that instance because of increased
uncertainty and risk aversion,” he said.

The Dow Jones Industrial Average rose 0.4 per cent, to 33,739.30, the S&P 500 gained 0.5 per cent and the Nasdaq Composite added 0.6 per cent. All 11 major S&P
500 sectors were advancing with materials and consumer staples leading gains, while technology was the slowest gainer.
</item 22>

<item 23>
Palestine’s growing tech industry has been literally blown apart by Israel’s war on Hamas (TechCrunch, 2023-10-14T07:46:27+00:00)
Nvidia, and other international companies, has outsourcing operations in Palestine. Apple has outsourcing operations, Microsoft has R&D, and they would even
like to see those expand. There’s companies that had 200 developers sitting in offices in Ramallah,” he said.

“I’ve talked to all of the heads of these different offices; most of them are in in Israel. They are very positive people who want to try to support the tech
industry there and those efforts have been working well and growing,” he added.

Indeed, one of the main Palestinian VC funds, Ibtikar, had recently raised its second fund of $30 million.

High-growth companies emerging from Palestine include Mena Analytics (data analytics, invested in by Flat6Labs); Olivery (last-mile logistics, Flat6Labs, Gaza
Sky Geeks Ibtikar Fund); Coretava (employee and customer loyalty); and SellEnvo (an Amazon fulfillment partner).
</item 23>

<item 24>
Office rents in Israel stay firm - for now (Globes English | Israel Business Arena, 2023-12-03T15:15:32+00:00)
Naimi says that the first building to be occupied, with an area of 35,000 square meters, "Is mostly marketed and there is already set to be occupancy." The
first company to move in as early as January is Audicodes, which has leased 10,500 square meters and is implementing finishing works. "In March-April,
additional companies will enter. Sheba Medical Center Tel Hashomer will also enter there and leased 2,600 square meters and will increase to 5,300 square
meters," he says.

Ben Zvi Klein thinks that as in other crises, when the crisis breaks everything halts but then we see buds of everything returning to work. But he also adds
that volumes are low but no different than before the war.

Ben Zvi Klein says, ""In the first two weeks of the war, people were in the market but the market was at a standstill and once again people started to wonder,
what will happen now and where are we going and how long will it take.
</item 24>

<item 25>
Psagot worth 80% less since Rani Zim bought it (Globes English | Israel Business Arena, 2023-11-05T13:10:32+00:00)
The existing bonds (series C) are currently traded at junk yields of around 16%, which makes it difficult to recycle the debt, hence the collateral required for
the bonds to be offered. Group Psagot believes that, once the move is completed, the yield on its bonds will fall to single-digit proportions, and that its
share price will rise accordingly.

"A rapid realization that it’s not for him"

So far, Zim has invested nearly NIS 130 million of his own capital in buying control of Psagot, including in a rights issue that the group made last summer. The
62% stake that Zim holds in Group Psagot, the public company (formerly called Value Capital) through which he bought the investment house, is currently worth
just NIS 64 million, meaning that he lost about half his investment within a short time.
</item 25>

<item 26>
&#039;Massive intel failure by Mossad&#039;: Hamas&#039; surprise attack on Israel shocks internet (Business Today | Latest Stock Market And Economy News India,
2023-10-07T15:37:43+00:00)
"The Israelis must be totally losing it right now."

the strategic planning that must have gone into this against one of the most high tech occupation and surveillance systems in the world will be studied by many,
the Israelis must be totally losing it right now https://t.co/oUX2rokEjh — Rania Khalek (@RaniaKhalek) October 7, 2023

Tarik Cyril Amar said: "And the intel, and the special forces training... both areas where Israel mythology will be very upset indeed."

And the intel, and the special forces training... both areas where Israel mythology will be very upset indeed. — Tarik Cyril Amar (@TarikCyrilAmar) October 7,
2023

Mjoachim, another user, said that Israel's defence forces have lost their fame. He said the IDF lost an army base, a general was captured right out of his
house.
</item 26>

<item 27>
Palestine’s growing tech industry has been literally blown apart by Israel’s war on Hamas (TechCrunch, 2023-10-14T07:46:27+00:00)
She added that a number of buildings in Gaza that are key to the tech industry there, such as Burj Al-Watan, had been destroyed by Israeli airstrikes and that
the tech industry is not the first priority for people in the urgent situation. “How can you possibly detach from the distressing reality and cling to the
remaining shreds of hope for your business?”

Mohammad Alnobani is a Palestinian founder of The Middle Frame, an Arab stock image platform powered by AI tools that aims to shatter stereotypes about the Arab
world through images and reducing bias in AI.

He told me he was on his way back from the One Young World Summit in Belfast, speaking about peace and reconciliation, and about to reach the borders to cross
to Palestine to get back to his family, when the war broke out.

“The borders closed down and I had to turn around and go back to Jordan,” he said. “I am still there, continuously checking on my family in Jerusalem, and
trying to reach out to my connections in Gaza.”
</item 27>

<item 28>
People are turning to Snap Map for firsthand perspectives from Gaza (TechCrunch, 2023-11-03T17:24:18+00:00)
Following the mass shooting at a high school in Parkland, Florida in 2018, students used the map to document and archive the nationwide classroom walkout
demanding stricter gun control. During the Black Lives Matter protests in 2020, Snapchat users posted videos expressing solidarity and recording instances of
police violence against protestors.

This also isn’t the first time that Snap Map has been used to demonstrate the disparity between Israeli cities and occupied Palestinian territories. The May
2021 court ruling to evict Palestinian families from Sheikh Jarrah prompted weeks of protests internationally, and violent fighting between Hamas and Israel. On
Snapchat’s heat map, Stories posted throughout Israel showed users washing their cars and celebrating their birthdays. Stories posted from Gaza documented a
neighborhood reduced to rubble.

Snap Map is especially relevant as other mapping sites limit features in the region at the request of the Israel Defence Forces (IDF). Google disabled live
traffic conditions in Israel and the Gaza Strip for Google Maps and Waze last week, Bloomberg reports, “out of consideration for the safety of local
communities.”
</item 28>

<item 29>
Israel's prince of public diplomacy (Globes English | Israel Business Arena, 2023-12-03T12:50:26+00:00)
Do the explanations produce greater acceptance?

"Yes. There is understanding that we must end this war by destroying the capabilities of Hamas, otherwise we will be in the same situation in another six
months. This is something I explain a lot to the Irish, for example. The Irish have been pressing for a ceasefire for a long time and I explain to them that if
we had taken their advice and stopped firing then little Emily Hand would still be in captivity, and if we take their advice now to agree to a ceasefire then
Hamas will commit more atrocities, because it will feel empowered and it will come out of this war with a feeling that the world has its back.

"We are being asked difficult questions about the dead on the other side and we must remind them that everyone who was killed in the Gaza Strip over the last
month would be alive today if Hamas had not started the atrocities on October 7, and then decided to fight in populated areas, while preventing people from
leaving despite all of Israel's efforts for over a month to evacuate civilians from the battle zones."
</item 29>

<item 30>
After warning, the EU opens investigation into X over alleged disinformation (TechCrunch, 2023-10-13T00:38:56+00:00)
EU turns up the heat on X over illegal content in wake of Israel-Hamas war

The European Union is cranking up the heat on Elon Musk-owned X. Late Thursday, the Commission sent the company a formal request for more information — after
issuing a public warning Wednesday about reports that illegal content and disinformation targeting the Israel-Hamas war is circulating on the platform, and
Twitter’s CEO sending a high-level (non specific) response to that warning.

The move could prefigure the opening of a formal investigation of X under the bloc’s content moderation rulebook, the Digital Services Act (DSA). If the
Commission moves ahead on that, it will be the first investigation opened under the DSA since a compliance deadline for so called “very large online platforms”
(aka VLOPs) kicked in this summer.

Non-compliance under DSA rules, meanwhile, could trigger fines of up to 6% of annual turnover, plus potential blocking of a service for repeated infringements.
X owner Elon Musk last projected revenues of about $3 billion for this year.
</item 30>

<item 31>
Psagot worth 80% less since Rani Zim bought it (Globes English | Israel Business Arena, 2023-11-05T13:10:32+00:00)
So what will happen now? When he put Psagot up for sale a few months ago, Zim was looking for a valuation of around NIS 400 million, similar to the valuation at
which he acquired it. But in the light of the current share price, and since market conditions in Israel in general indicate that it will be hard to find a
buyer who wants to do a deal at this time, it’s not certain that a deal is in the offing. At any rate, Group Psagot recently announced that Rani Zim was
stepping down as chairperson, to be replaced by Daniel Leventhal.

Published by Globes, Israel business news - en.globes.co.il - on November 5, 2023.

© Copyright of Globes Publisher Itonut (1983) Ltd., 2023.
</item 31>

<item 32>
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
</item 32>

<item 33>
Office rents in Israel stay firm - for now (Globes English | Israel Business Arena, 2023-12-03T15:15:32+00:00)
Less than a month before the war, "Globes" reported a huge deal in which Amnon Shashua's unicorn AI21 Labs announced it was leasing 7,000 square meters for NIS
15 million annually in Tel Aviv's Da Vinci project.

It will now be interesting to see when the next such big deal for office space is signed in Tel Aviv following the impact of the Israel-Hamas war. Sources in
the income-producing property sector in Israel say that over the past few weeks there has been some interest in the sector, although mainly for smaller deals
involving hundreds of square meters each.

The reports: "No change in rents

Azrieli Group (TASE: AZRG), is one of the biggest companies in the sector, with 15 office buildings comprising 632,000 square meters of space and 97% occupancy.
Last week Azrieli published its financial results for the third quarter of 2023 saying that the company had not been impacted by the war.
</item 33>

<item 34>
Israeli girl spends 9th birthday in 'tunnels of Gaza,' with 'no friends, 'no light,' says distraught father (FOX News - Lifestyle, 2023-11-17T09:00:48+00:00)
Hand shared stories of his beautiful girl and the ugly circumstances of her abduction in an interview at Central Synagogue in Midtown Manhattan.

Hand himself is not Jewish.

He was born in Dublin, Ireland, and raised Roman Catholic before moving in 1992 to Israel — a nation he called a multicultural "paradise" up until Oct. 7.

He last saw Emily the night of Oct. 6 at dinner in the communal dining room of the kibbutz.

She asked after dinner if she could sleep over her friend’s house.

He agreed and kissed her goodbye.

ISRAELI MOM RECOUNTS LAST CALL FROM TERRIFIED DAUGHTER AS ‘BRING THEM HOME NOW’ VOWS FIND HAMAS HOSTAGES

Initial reports that Emily had been killed were later refuted by official accounts.

"We had an eyewitness seeing her being led away by the terrorists with her friend where she was doing a sleepover and the mother of that friend.
</item 34>

<item 35>
Israel's prince of public diplomacy (Globes English | Israel Business Arena, 2023-12-03T12:50:26+00:00)
It's amazing to see every day when we all assess the situation, how all these bodies put their egos aside and I'm proud to be a part of it. If any channel wants
an official spokesperson for the Israeli government, then we will be there because we cannot abandon the battlefield."

The world does not make life easy for Israel's spokespeople, to say the least, compared with the ease with which the Hamas narrative is adopted. "I remember an
interview the day after the bluff about the Al-Ahli hospital, which the Palestinians claimed had been hit by an Israeli missile, killing 800 civilians, but in
the end it turned out that it was actually by a splinter group of Islamic Jihad, and that no hospital was destroyed and certainly not 800 people were killed. I
explained to them in Sky News that Hamas lies and makes up numbers and the reporter asks me almost speechless with surprise, if I doubt Hamas' numbers."

Levy describes these moments as intensely frustrating.
</item 35>

<item 36>
Israel's blockade of Gaza means that a region the size of Philadelphia faces a real risk of starvation, says Peace Studies scholar (Fortune,
2023-10-13T19:50:48+00:00)
This stopped all food, fuel and medical supplies from entering the region.

Gaza’s isolation

The Palestinian enclaves of West Bank and Gaza – which are generally lumped together in economic analyses – both have small economies that run a massive deficit
of US$6.6 billion in losses each year, as the value of the imports they receive greatly outweighs the value of the items they produce and sell elsewhere.

More than 53% of Gaza residents were considered below the poverty line in 2020, and about 77% of Gazan households receive some form of aid from the United
Nations and other groups, mostly in the form of cash or food.

Gaza’s weak economy is caused by a number of complex factors, but the largest is the blockade and the economic and trade isolation it creates.

For the average Gazan, the blockade has several practical effects, including people’s ability to get food.
</item 36>

<item 37>
&#039;Massive intel failure by Mossad&#039;: Hamas&#039; surprise attack on Israel shocks internet (Business Today | Latest Stock Market And Economy News India,
2023-10-07T15:37:43+00:00)
Hamas is an excuse, new lands are wonderful



I definitely support Israel pic.twitter.com/AbLdeazQjR October 7, 2023

Israeli Prime Minister Benjamin Netanyahu said that since this morning, Israel had been at war and its first objective was to clear out the hostile forces that
infiltrated its territory. "The second objective, at the same time, is to exact an immense price from the enemy, within the Gaza Strip as well," he said, adding
that the third objective was to reinforce other fronts so that nobody should mistakenly join this war. "We are at war. In war, one needs to be level-headed. I
call on all citizens of Israel to unite in order to achieve our highest goal – victory in the war," Netanyahu said.

Since this morning, the State of Israel has been at war. Our first objective is to clear out the hostile forces that infiltrated our territory and restore the
security and quiet to the communities that have been attacked.
</item 37>

<item 38>
ASX rises after Wall Street gains on rate optimism; Oil drops (The Sydney Morning Herald, 2023-10-10T23:50:33+00:00)
The Australian dollar was US64.20¢ at the close as the US dollar fell for a fifth straight day, its longest losing streak since July. ‘Everybody has one eye on
the Middle East conflict and one eye on what’s happening with bond yields.’ John Praveen, managing director at Paleo Leon The 10-year Treasury yield came off
its 16-year peak, on track for its steepest single-day drop since May, as trading resumed in the US bond market, which had been closed for a holiday on Monday.
Ten-year yields tumbled as much as 18 basis points to 4.62 per cent. Fed swaps currently show about a 60 per cent chance the Fed will stay on hold in December,
compared with 60 per cent odds on another interest rate rise by then, just a week ago. But while oil prices eased after Monday’s rally, investors were still
closely monitoring developments the Middle East.

Israeli air strikes attacked Gaza on Tuesday, razing entire districts in the densely populated and impoverished enclave.
</item 38>

<item 39>
Office rents in Israel stay firm - for now (Globes English | Israel Business Arena, 2023-12-03T15:15:32+00:00)
According to the Central Bureau of Statistics, between 2020 and 2022, construction was begun on 3.56 million square meters of office space.

Avison Young Israel co-CEO Guy Amosi says, "I am now doing four or five deals for companies that must rent space. Not large-scale deals. There are a few
companies that end contracts or companies that grow and want more space. On the other hand, Midtown was written off when it was built next to Azrieli and now
these are the most sought-after towers. Everything is a question of how long will it take to occupy. In the end, everything will be occupied."

Amosi says that there are many areas in the central region, which in his opinion he fears could remain empty for a long time before they are occupied. He says,
"A company asked us to find them 15,000 square meters and asked us to map out options for offices from Rishon Lezion to Kfar Saba.
</item 39>

<item 40>
Meta has a moderation bias problem, not just a ‘bug,’ that’s suppressing Palestinian voices (TechCrunch, 2023-10-19T23:43:15+00:00)
“The first is with their legal occupier. The second war is with the entire Western media landscape, and when I say the entire landscape, I mean social media.”

Meta’s alleged shadowbanning

Instagram users accuse Meta of suppressing more than just Stories related to Palestine.

Creators say engagement on their posts tanked specifically after they publicly condemned Israel’s response to the Hamas attack as excessively violent. Some,
like Jabr, say they were restricted from posting or going live, while others say Instagram flagged their content as “sensitive,” limiting its reach. Users also
allege their posts were flagged as “inappropriate” and removed, even if the content adhered to Instagram’s Community Guidelines.

Meta’s representative didn’t address the other accusations of censorship beyond just Story visibility and did not respond to TechCrunch’s follow-up questions.
When asked for comment, Stone directed TechCrunch to Meta’s updated newsroom post, which said Meta identified and fixed a “bug” that prevented users from going
live.
</item 40>

<item 41>
A comprehensive list of 2023 tech layoffs (TechCrunch, 2023-09-28T20:04:20+00:00)
Insightec

Is reportedly laying off 100 employees, with 60 from the company’s Israel headquarters.

Udaan

Reportedly laid off up to 150 employees in a restructuring effort. This month, the business-to-business e-commerce startup scored $340 million in new funding.

Enphase

Is reducing their workforce by around 10%, impacting roughly 350 contractors and employees, president and CEO Badri Kothandaraman wrote in a blog post December
18.

Arm Holdings PLC

Reportedly laid off more than 70 software engineers in China and will relocate some roles.

Delivery Hero

Is shutting down operations in Taiwan and Turkey and plans to eliminate roles at its Berlin headquarters, the company said December 18.

eBay

Is reportedly eliminating nearly 10% of its workforce in Israel. It’s the company’s second round of layoffs this year.

Intel

Will cut 235 employees at its Folsom office campus at the end of the year, the company reported to state employment officials December 15.
</item 41>

<item 42>
Israel’s startup ecosystem: down but not out (TechCrunch, 2023-10-13T19:10:07+00:00)
“As we come out of the initial shock and horror of the attack, many tech workers and executives see it as their duty to keep the tech industry up and running.
Technology is Israel’s biggest export and the main engine of our economy and with a long and difficult war ahead, it’s crucial that we keep working and
innovating,” he told TechCrunch.

Sharon Seeman, a partner at YL Ventures, says that it’s important that companies maintain communication with customers. “Ensuring the continuity of business
operations is vital for Israeli startups in maintaining their customer relationships,” she said.

What might be a more tricky situation will be when startups come around to the inevitable cadence of their existence: raising money to scale their operations,
and then doubling down and scaling those operations. Should the region and country continue to be at war, how will that play out with would-be startup investors
and the LPs of startup investors?

OurCrowd founder and CEO Jon Medved believes that in the long run, the Israeli startup ecosystem will remain reslient.
</item 42>

<item 43>
&#039;Massive intel failure by Mossad&#039;: Hamas&#039; surprise attack on Israel shocks internet (Business Today | Latest Stock Market And Economy News India,
2023-10-07T15:37:43+00:00)
Truly disturbing acts of terror directed at civilians".

Some of the images coming out of Sderot over the last few hours are reaching degrees of horror that I dont really think I can use words to properly describe.
Truly disturbing acts of terror directed at civilians. — OSINTtechnical (@Osinttechnical) October 7, 2023

Commenting on the coordinated attack, Rania Khalek, a journalist, said that the strategic planning that must have gone into this against "one of the most
high-tech occupation and surveillance systems in the world" will be studied by many. "The Israelis must be totally losing it right now."
</item 43>

<item 44>
Israel’s startup ecosystem: down but not out (TechCrunch, 2023-10-13T19:10:07+00:00)
“There is no doubt that in the long run — a year or more — Israel’s tech ecosystem will emerge from this war, stronger, bigger, with more investment and returns
for investors,” he said. “Israel’s tech ecosystem has well proven its resilience in past conflicts with Hamas. Israel is focused on deep tech, semiconductors,
AI, mobility, fintech, cybersecurity, quantum, agtech, the cloud, devops, clean energy and so much more and as the future unrolls, these areas will grow in
importance and Israel will continue to play a leading role in all of them.”

Oren Yunger, managing partner at GGV, says his firm will do what it takes to make sure that the Israeli startups in his company’s portfolio don’t go bankrupt
due to the war.

“I can say with absolute confidence — even if we don’t know how long it’s going to take and who’s going to be affected — I am 100% sure that none of our
companies will go bust as a result from this moment in time,” he said.
</item 44>

<item 45>
Israel's prince of public diplomacy (Globes English | Israel Business Arena, 2023-12-03T12:50:26+00:00)
Today I miss the days when we were on the verge of a civil war because of a gender partition (in Dizengoff Square)."

"It's so ridiculous what we argued about and what we pulled our hair out over for before October 7, a date that reminds us all of the big picture, why we are
here, why we owe each other and in the end also love each other. It's sad that it took such a tragedy to remind us of the importance of unity in the nation, but
we must maintain it."

Published by Globes, Israel business news - en.globes.co.il - on December 3, 2023.

© Copyright of Globes Publisher Itonut (1983) Ltd., 2023.
</item 45>

<item 46>
Israel's prince of public diplomacy (Globes English | Israel Business Arena, 2023-12-03T12:50:26+00:00)
As a Jewish kid born and raised in London to parents who had moved there from Israel, Eylon Levy dreamed about serving as a spokesperson for the State of
Israel. He would sit and watch the then Israeli ambassador to the UK Mark Regev on television and say to himself, "That's what I want to do when I grow up."

Today, aged 32, that is exactly what he is doing - battling day and night on screens to make the world acknowledge the atrocities and the reality forced on
Israel since October 7, as a government spokesperson to the international media at the National Public Diplomacy Directorate in the Prime Minister's Office.

He tells "Globes," "Perhaps you won't believe it but it has always been my dream to act as a spokesperson for the state. It's a shame that it's in such painful
circumstances. The legendary Mark Regev and myself have been working shifts on the TV channels worldwide and I remember how I watched him as a kid in London and
wanted to do what he is doing."
</item 46>

<item 47>
"There are no sacred numbers" (Globes English | Israel Business Arena, 2023-10-12T18:50:29+00:00)
The banking system is stable, and there is enough liquidity in the system. The behavior of the investment community in Israel, including the financial
institutions, indicates high confidence in the economy’s resilience and financial strength. It’s important to maintain a level-headed, correct economic policy
that will preserve this ‘asset.’"

What about the economic cost of the war?

"As with any war, the current war has and will have direct and indirect impacts. The war will substantially raise defense spending in the coming years, for
procurement of equipment, ammunition, and advanced systems in accordance with the new needs. Another direct expense is payment for the reserve duty days of
those mobilized. Given current interest rate levels around the world, the cost of servicing public debt as a proportion of GDP will rise. Besides all this,
there will be a decline in state revenues from taxation and a rise in the fiscal deficit."

How can this larger deficit be financed?
</item 47>

<item 48>
Palestine’s growing tech industry has been literally blown apart by Israel’s war on Hamas (TechCrunch, 2023-10-14T07:46:27+00:00)
The UN has warned of “devastating humanitarian consequences” from these latest moves. A total blockade on the territory is being enforced with fuel, food and
water running out. Israel says it won’t lift the restrictions unless Hamas frees all hostages.

Speaking to Ryan Sturgill, an American national and former head of the Gaza Sky Geeks (GSG) accelerator run by sponsor Mercy Corps, an NGO aid organization, the
situation on the ground appears dire, after waves of shelling by the Israeli military.

“The area around the the Mercy Corps building, which housed Gaza Sky Geeks, has been leveled. The structure is standing but blown out. The front of it is sort
of ripped off,” he said.

Gaza Sky Geeks is the largest tech hub in Palestine, providing a wide range of tech training at scale. In 2022, 5,000 coders and developers from across the West
Bank and Gaza graduated from the program.
</item 48>

<item 49>
Israel thwarts Hamas on the financial battlefield (Globes English | Israel Business Arena, 2023-11-19T19:05:30+00:00)
They’ve given us valuable information that we’ve passed on to the security agencies, about organizations they didn’t necessarily know about, and people backing
them, all in real time. At the same time, they’ve issued alerts to increase vigilance among the US public about terror financing."

On October 18, the US Treasury Department's Office of Foreign Assets Control (OFAC) announced that it had imposed sanctions on 10 key Hamas operatives and
financial facilitators in Gaza and elsewhere including Sudan, Turkey, Algeria, and Qatar. The statement read, "This action targets members managing assets in a
secret Hamas investment portfolio, a Qatar-based financial facilitator with close ties to the Iranian regime, a key Hamas commander, and a Gaza-based virtual
currency exchange and its operator… To date, the Treasury has targeted nearly 1,000 individuals and entities connected to terrorism and terrorist financing by
the Iranian regime and its proxies, including Hamas, Hezbollah, and other Iran-aligned terrorist groups in the region."
</item 49>

<item 50>
Office rents in Israel stay firm - for now (Globes English | Israel Business Arena, 2023-12-03T15:15:32+00:00)
He says, "Everyone was burned by Covid. A property owner who gave a discount at the beginning of Covid realized this by the end of Covid, when the office
opposite the one leased out at a discount of NIS 100 per square meter was being rented out for NIS 140 per square meter. The property owners are not under
pressure because they rented most of their space during the peak periods of 2021-2022. Those who are under pressure may be companies that are trying to sublet
their properties and here we see attractiveness in prices for fully furnished properties.

"We have been living here for years with fighting in the background. If the war continues, people may want to break a contract. As the economy returns to work
because kindergartens and schools are opening, there is a general feeling of an economy returning to normal alongside the war, and it is possible to start going
to work.
</item 50>

<item 51>
If your startup doesn’t seem impossible at first, it’s not hard enough (TechCrunch, 2023-11-03T19:05:30+00:00)
Security researchers found that the feature, introduced in iOS 14, was not working as intended.

$400 million security acquisition: At a time when the tech industry in Israel is disrupted due to political events, Palo Alto Networks is acquiring Israeli tech
company Dig Security for an estimated $400 million. This acquisition will bolster Palo Alto’s cloud security-focused Prisma business.

I guess we gotta pay up: Paying off hackers in the event of a ransomware attack is pretty common practice, but it comes with a ton of pitfalls: You are trusting
anonymous criminals to do what they promised, and you may potentially be violating U.S. sanctions laws along the way.

What’s brewing on the silicon farm?

Apple’s “Scary Fast” October event saw the announcement of their new M3 chip lineup that includes M3, M3 Pro, and M3 Max. These chips, which were the highlight
of the event, will be integrated into the new 24-inch iMac and the new MacBook Pros.
</item 51>

<item 52>
Dissecting impact of Israel-Hamas conflict on markets  (Business Line, 2023-10-14T15:20:36+00:00)
India shipped goods around $8billion to Israel. Petroleum products account for 65 per cent of the exports, followed by gems and jewellery (15 per cent) and
electrical machinery (3 per cent). Trade can be adversely impacted if operations at the Israeli ports are disrupted. Fertiliser movement from Israel’s Port of
Ashdod accounts for 3 per cent of global potash supply. Any disruption on this front will also be a dampener.

But, what if the current hostilities turn into a full-scale conflict?

What supports this proposition is the fact that while there have been many conflicts between Israel and Hamas in the past decades, there have been none of this
intensity. With at least 1,200 Israelis killed, this has been the biggest single-day killing of Jews since Holocaust, and Israel opposition is also united in
retaliating. Israel has termed it a ‘War’, formed a war management cabinet with a key opposition member, and vowed to change the look of the ‘Middle East’.
</item 52>

<item 53>
WebSummit derailed by founder’s public fight with those supporting Israel in Hamas conflict (TechCrunch, 2023-10-16T21:14:56+00:00)
We want to reiterate our devastation for the loss of innocent life in Israel and Gaza. We strongly condemn the horrific attacks by Hamas on Israelis. Web
Summit’s mission is to connect people and ideas changing the world from all around the globe. The more voices we have from around the world, the more we can
help change the world for the better,” she added. “We are saddened to hear that some Israelis in the tech community will no longer be attending Web Summit. We
regret any hurt caused and extend our deepest sympathies to everyone who has lost loved ones. We hope for peaceful reconciliation.”

The spokesperson said that last year’s event attracted about 71,000 people and this year it’s on track to “max out” at 70,000.

A public page in Notion titled “techcondemingterror” is tracking the growing response. It now includes press clippings, comments from a number of leaders in
Israel’s technology industry and comments.
</item 53>

<item 54>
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
</item 54>

<item 55>
Israel's defense undone by reliance on technology (Globes English | Israel Business Arena, 2023-11-05T13:35:33+00:00)
Shiloh, which is currently subordinate to the Ministry of Defense, was established following State Comptroller reports about the lack of coordination and
synchronization between the Ministry of Defense and the IDF units; and lead a new border defense concept based on sensors and other technologies for gathering
intelligence and thwarting infiltration; strengthening the Air Force in the form of additional aircraft and armaments; and strengthening the operational end of
the regular front units.

All this, while at the same time closing down armored battalions and consolidating helicopter squadrons. Ground force technological capabilities were also
addressed, such as improved coordination between the infantry and air forces in air-to-ground actions, or identifying terrorists and weapons in an urban
environment. However, there is a problem at the outset, says, Prof. Eviatar Matania of Tel Aviv University School of Political Sciences, Government and
International Affairs, and founder and first director general of the Israel National Cyber Directorate: a large gap between the technology and the officers
expected to implement it as part of the security concept.
</item 55>

<item 56>
After warning, the EU opens investigation into X over alleged disinformation (TechCrunch, 2023-10-13T00:38:56+00:00)
In this case, failure to reply by the deadline could lead to the imposition of period penalties,” the EU added.

Earlier this year, Musk pulled out of the EU’s Code of Practice on online disinformation. In a response to X leaving the voluntary Code, Breton warned:
“Obligations remain. You can run but you can’t hide.”

In recent days, TikTok and Meta have also been warned by the EU over disinformation related to the Israel-Hamas war. But back in September, a study commissioned
via the EU’s Code of Practice suggested X is the worst of the major platforms when it comes to spreading disinformation.

This report was substantially revised to clarify a number of aspects, including — most saliently — that the EU has sent a formal request for information to X at
this point. This could prefigure a formal announcement of an investigation but is not, yet, that formal technical step.
</item 56>

<item 57>
Psagot worth 80% less since Rani Zim bought it (Globes English | Israel Business Arena, 2023-11-05T13:10:32+00:00)
Psagot recently completed the sale of one third of its mutual funds business and its entire portfolio management business to Kessem, of The Phoenix Holdings
group, for NIS 200 million. The sale of the mutual funds will yield a gain to Psagot of NIS 90 million, which will be posted in it fourth quarter financials.
That amount is equivalent to the entire company’s current market cap, which, if you will, means that the rest of its business is valued at zero.

"There’s a considerable difference between commercial centers and the world of finance," a capital market player says. "People think that if they are good
managers, they can manage anything, but that isn’t necessarily so. To succeed in the capital market you have to be able to bring in the best investment managers
and create DNA in the organization. There are many elements that are not similar to real estate or retailing, and the mere fact that a person has financial
insight doesn’t mean success on the capital market.
</item 57>

<item 58>
Israel's defense undone by reliance on technology (Globes English | Israel Business Arena, 2023-11-05T13:35:33+00:00)
At that time, the Ministry of Defense claimed it would be integrated into the "Smart and Lethal Border" project that was being tested along the northern border
of the Gaza Strip which, the Ministry of Defense stated, included mobile robots and military drones for carrying out defense missions, without endangering
soldiers' lives.

At the time of the completion of the fence, Prime Minister Benjamin Netanyahu, then in the opposition, referred mainly to the below-ground aspect, saying that
"Any time Hamas terrorists have tried to penetrate the border settlements through the tunnels, they were terminated underground. The below-ground barrier
surrounding the Gaza Strip has already saved many lives." Then-Minister of Defense Benny Gantz said, "The barrier, which is a superior initial technological and
inventive project that sets an iron wall, sensors and concrete between it and the residents of the south. It provides a sense of personal security that will
allow this beautiful region to continue to grow."
</item 58>

<item 59>
Palestine’s growing tech industry has been literally blown apart by Israel’s war on Hamas (TechCrunch, 2023-10-14T07:46:27+00:00)
Last time I was in Gaza a year ago, almost everyone I talked to asked me how they could get a job and leave Gaza. They were worried about more bombings and
wanted to bring their children up in a place without such a high risk. These people just want to live normal lives.”

Those who are living in the West Bank say the activity in Gaza has had an inevitable impact.

“For a Palestinian young woman like me living in the West Bank, I can confirm that there has been a noticeable freeze in terms of activity,” said Leen Abubaker
of Flow Accelerator and co-founder at Sawaed19. “Tech companies are either operating on a very limited scale, with employees struggling to reach their offices
in the West Bank due to unsafe roads blocked by Israeli occupation forces and settlers, or they have been forced out of business entirely in Gaza.”
</item 59>

<item 60>
Israel's defense undone by reliance on technology (Globes English | Israel Business Arena, 2023-11-05T13:35:33+00:00)
There had been a second line of defense, observation balloons, but for unknown reasons, all three had stopped working some weeks before the attack, and repairs
were postponed until "after the holidays."

Israel’s drone warfare fleet, which is capable of jamming signals of a hostile drone, and the attack drone fleet, known for warfare against incendiary balloons,
also did not work for unknown reasons, and dozens of Hamas drones operated without interruption. The IDF's Iron Beam high energy laser (HEL) interception
system, which was developed for such cases, among other things, has not yet entered into operational activity after many years of development. All allowed the
Hamas terrorists to quickly reach the IDF bases along the Gaza border, disable the information and communications technology (ICT) systems, neutralizing the
ability to call reinforcements without arousing much suspicion at IDF Kirya headquarters in Tel Aviv.

Above all there was a sense of security and belief in technology and the sophisticated barrier’s ability to prevent any form of intrusion.
</item 60>

<item 61>
&#039;Massive intel failure by Mossad&#039;: Hamas&#039; surprise attack on Israel shocks internet (Business Today | Latest Stock Market And Economy News India,
2023-10-07T15:37:43+00:00)
Hamas' surprise attack on Israel has shocked many who are now questioning the country's famed intelligence agency Mossad, which is known for its
intelligence-gathering capability. For some, the belief that Mossad was among the best in the spying world was shattered today when Hamas carried out the
biggest coordinated attack in Israel and captured some territory in southern Israel. It is not the attack that has surprised people but the scale at which Hamas
operated and got control of some military bases and soldiers.

Also Read: Israel at war: Hamas cells, military compounds destroyed, US backs Tel Aviv; all you need to know

Younis Tirawi, who reports on Palestinian Affairs, said that Hamas militants had taken over Sderot police HQ and armored vehicles in the town. An analyst wrote
that some of the images coming out of Sderot over the last few hours were reaching degrees of horror "that I don't really think I can use words to properly
describe.
</item 61>

<item 62>
Israel thwarts Hamas on the financial battlefield (Globes English | Israel Business Arena, 2023-11-19T19:05:30+00:00)
On October 27, OFAC imposed a second round of sanctions on key Hamas-linked officials and financial networks. The statement read, "Today’s action targets
additional assets in Hamas’s investment portfolio and individuals who are facilitating sanctions evasion by Hamas-affiliated companies. The Treasury is also
designating a Hamas official in Iran and members of Iran’s Islamic Revolutionary Guard Corps (IRGC), as well as a Gaza-based entity that has served as a conduit
for illicit Iranian funds to Hamas and Palestinian Islamic Jihad (PIJ)."

The US is not the only one. Europe has also been mobilized in the economic fight against terrorism. "On the third day of the fighting, my colleagues from the
Netherlands and Germany, both veteran heads of their authorities for the prohibition of money laundering, phoned to let me know they wanted to establish an
international task force to assist Israel in the fight against the financing of Hezbollah, Islamic Jihad, and all terrorist organizations and their satellites.
</item 62>

<item 63>
Israel’s startup ecosystem: down but not out (TechCrunch, 2023-10-13T19:10:07+00:00)
The world is still coming to terms with Hamas’ deadly attacks on Israelis last weekend — and everything else that has unfolded so far in the aftermath,
including the barrage of retaliation strikes on Gaza.

Undoubtedly, the ramifications for the technology ecosystem pale in comparison to the human toll that the fighting is taking, on both sides. But when
considering how the wider region will weather the destruction, and one day recover, it’s an important industry to consider. Please also read here about how this
is playing out for Palestinians in Gaza and beyond. And a below, we show how a look at how the situation is playing out in the startup ecosystem in Israel sheds
light on its impact to the country as a whole.

In such a small country, just about everyone knows someone who was directly affected by the attacks, or someone involved in the subsequent defense and
retaliation — and often all three.

Technology is, without question, a giant part of Israel’s economy.
</item 63>

<item 64>
Psagot worth 80% less since Rani Zim bought it (Globes English | Israel Business Arena, 2023-11-05T13:10:32+00:00)
"Rani and Psagot suffered from a lot of bad luck, because sometimes it’s all a matter of timing," a senior capital markets source told "Globes". "Since he
bought Psagot, three significant things happened that affected the company. First of all, interest rates rose, and if there’s one thing that a financial marker
doesn’t like, it’s interest rate hikes, particularly in the case of a leveraged deal."

To finance the acquisition, Zim took a loan of NIS 255 million from Mizrahi Tefahot Bank, which he offloaded onto the acquired investment house. NIS 120 million
is still outstanding.

"A second factor," the source continued, "is the judicial overhaul promoted by the government in the first nine months of the year, which didn’t exactly
contribute to the financial markets, with a great deal of money leaving Israel.
</item 64>

<item 65>
Palestine’s growing tech industry has been literally blown apart by Israel’s war on Hamas (TechCrunch, 2023-10-14T07:46:27+00:00)
That strategy has seen Israel pummeling the “Gaza Strip” with bombs to eradicate it of Hamas and to get its hostages back. Over 1,500 people in Palestine so far
have been killed as a result. The tech industry in Israel — the country’s biggest export and its biggest single contributor to GDP — is also taking a big knock,
but inevitably the impact on the smaller and more fragile ecosystem in Gaza has been significantly more serious. The physical, economic and societal destruction
resulting from that leaves any future for the tech industry there in doubt.

Quite simply, there is no escaping the consequences of the war for anyone, let alone tech workers.

“What is happening to tech in Gaza is that Israel is crunching it. Obliterating it,” one source inside the territory told TechCrunch.

Israel has now amassed soldiers near the north of Gaza, ahead of an expected ground offensive into the densely populated enclave. About 1.1 million people
living in northern areas have been told to leave in the next day.
</item 65>

<item 66>
Meta has a moderation bias problem, not just a ‘bug,’ that’s suppressing Palestinian voices (TechCrunch, 2023-10-19T23:43:15+00:00)
At the recommendation of its Oversight Board, Meta conducted a third-party due diligence report about the platform’s moderation during the May 2021 conflict.
The report found that Arabic content was flagged as potentially violating at significantly higher rates than Hebrew content was, and was more likely to be
erroneously removed. The report noted that Meta’s moderation system may not be as precise for Arabic content as it was for Hebrew content, because the latter is
a “more standardized language,” and suggested that reviewers may lack the linguistic and cultural competence to understand less common Arabic dialects like
Palestinian Arabic.

Has anything improved?

Meta committed to implementing policy changes based on the report’s recommendations, such as updating its keywords associated with dangerous organizations,
disclosing government requests to remove content and launching a hostile speech classifier for Hebrew content. Abukhater added that Meta has improved its
response to harassment, at least in comparison to other social media platforms like X (formerly Twitter).
</item 66>

<item 67>
Palestine’s growing tech industry has been literally blown apart by Israel’s war on Hamas (TechCrunch, 2023-10-14T07:46:27+00:00)
Sturgill said that as well as the intensely difficult conditions in Gaza, which is being hit by Israeli missiles, the situation in Ramallah is “super tense. I
feel like the situation is going to get significantly worse there over the coming weeks.”

Iliana Montauk, co-founder and CEO of Manara — a social impact startup funded by Y Combinator, Seedcamp, Reid Hoffman, Eric Ries, Marc Benioff, Paul Graham, and
Jessica Livingston, among others — told TechCrunch via email that connectivity has decreased significantly in the past 24 hours.

“Though Gaza has been bombed many times before, this time is completely different for the tech sector for several reasons. Electricity was cut off to the entire
[Gaza] strip. A significant amount of infrastructure has been bombed (including both ISPs and many tall apartment buildings that hold cell phone towers). Entire
middle-class neighborhoods are being destroyed.”
</item 67>

<item 68>
Israel's prince of public diplomacy (Globes English | Israel Business Arena, 2023-12-03T12:50:26+00:00)
He was also active in the protests against the government's judicial reform.

So how does that all fit together - one day you are at a demonstration against the government and the next day you are its spokesperson?

"Like many, I participated in the protests against the reform. It's no secret. There was Israel before October 7 and there is Israel after. Nothing will return
to what it was before. There is now only one task: to win the war, and for that we must put the wars of the Jews aside and unite."

This is also the message with which Levy wants to conclude the interview. "It's amazing to see how Israeli society has come to its senses after the traumas. One
of our strengths is that everyone works for everyone," he says proudly. "When I left synagogue on Yom Kippur after the concluding services and I saw what was
happening in Dizengoff Square with all the shoving and the shouting, I found myself on the verge of tears.
</item 68>

<item 69>
Palestine’s growing tech industry has been literally blown apart by Israel’s war on Hamas (TechCrunch, 2023-10-14T07:46:27+00:00)
Silicon Valley had taken an increasing interest in Palestine as a tech hub, but like the ecosystem itself, it’s nascent: To date, those working in the region
estimate that as much as $10 million has been invested in the Palestinian tech ecosystem.

Notably, in 2017, Salesforce founder and CEO Marc Benioff joined Silicon Valley luminaries in backing the first-ever coding academy to be created in Gaza.

Gaza Sky Geeks, an Alphabet-backed initiative based in Gaza that provides pre-seed investments, training and technology resources to Palestine’s Gazan
population, has been a beacon of entrepreneurship in the region.

All of that is now effectively gone, like the buildings in Gaza itself.

Israel is currently retaliating militarily against the attacks on its people, on its soil, and the hostages subsequently taken by Hamas — the ruling
organization in Gaza that kidnapped at least 150 people and took them into Gaza during brutal attacks on Israel last weekend that killed 1,300 people.
</item 69>

<item 70>
ASX rises after Wall Street gains on rate optimism; Oil drops (The Sydney Morning Herald, 2023-10-10T23:50:33+00:00)
Billionaire investor Paul Tudor Jones told CNBC the current geopolitical environment was the “most threatening and challenging” he’d ever seen following Hamas’s
attack on Israel over the weekend and predicted the US will enter into a recession early next year. The shekel regained its footing as the central bank duelled
short sellers to contain the market fallout from Israel’s conflict with militant group Hamas. European gas prices jumped, with Finland on high alert as it
suspects a gas pipeline leak in the Baltic Sea was caused by a deliberate act of destruction, fuelling concerns about the safety of Europe’s energy
infrastructure. Base metals sank amid fresh fears over property turmoil in China. Tweet of the day

Quote of the day “This is as strong a level of confidence in the market that we have seen since before COVID,” said The Leasing Agency group managing director
Terence Yeh as the return of international students and a growing number of apartments in inner-city Melbourne provides a shot in the arm for CBD hospitality
businesses.
</item 70>

<item 71>
Meta has a moderation bias problem, not just a ‘bug,’ that’s suppressing Palestinian voices (TechCrunch, 2023-10-19T23:43:15+00:00)
“And so I think that is what is the most problematic right now about that particular rule, and the way that it’s enforced.”

Over the 13 days leading up to the ceasefire between Hamas and Israel, 7amleh documented more than 500 reports of Palestinian “digital rights violations,”
including the removal and restriction of content, hashtags and accounts related to the conflict.

Meta blamed some of the instances of perceived censorship to technical issues, like one that prevented users in Palestine and Colombia from posting Instagram
Stories. It attributed others to human error, like blocking the hashtag for Al-Aqsa Mosque, the holy site where Israeli police clashed with Ramadan worshippers,
because it was mistaken for a terrorist organization. The company also blocked journalists in Gaza from WhatsApp without explanation.

The same month, a group of Facebook employees filed internal complaints accusing the company of bias against Arab and Muslim users. In internal posts obtained
by BuzzFeed News, an employee attributed the bias to “years and years of implementing policies that just don’t scale globally.”
</item 71>

<item 72>
Office rents in Israel stay firm - for now (Globes English | Israel Business Arena, 2023-12-03T15:15:32+00:00)
It reminded me of the feeling during Covid, when there were ghost offices and nothing was happening. As time goes by, people come back to the offices. They
really want to leave home and get to work. Most offices have emergency shelters, and relative to residential areas, most of them are protected. I live in Tel
Aviv and during the fighting, when schools were closed, my children came with me to the office, because there is a shelter there and the house only has a
stairwell.

"In the last three weeks, we feel that the market is returning to activity - but we entered this war when the office market was already stuttering. There were
no huge deals, because there are no huge hiring in high-tech or big deals of tens of thousands of meters for the big companies. There are small and medium-sized
deals. There are quite a few inquiries from high-tech and service companies looking for 1,000-2,000 square meters who want to expand.
</item 72>

<item 73>
"There are no sacred numbers" (Globes English | Israel Business Arena, 2023-10-12T18:50:29+00:00)
It’s important to talk to the private sector, and to understand in every place and every industry what the main damage is and what they need in order to get
back to normal. It should be done professionally, preferably with no politicization of the recommendations."

What do you think the Bank of Israel should do in its next interest rate decision, on October 23?

"It’s still to early to tell how the war will affect the rate of inflation in the short and medium term. Just as there are new inflationary factors, such as the
depreciation of the shekel, there will also be factors working in the opposite direction, given the expected decline in private consumption, tourism, and other
items.

"As with fiscal policy, here too a country at war is allowed to deviate temporarily from the set inflation target. At the moment there is no surge in inflation
expectations, and the investment community is aware of the existence of index-linked assets and the exchange rate that can assist in hedging inflation risk.

"As for cutting the interest rate, it’s too early to consider that.
</item 73>

<item 74>
"There are no sacred numbers" (Globes English | Israel Business Arena, 2023-10-12T18:50:29+00:00)
I find it hard to understand how a war like this landed on us in a country as powerful as Israel. But we have no choice but to win."

As for the effect of the war on economic activity, Leiderman says: "First of all, the duration and character of the war will have a decisive impact on the depth
of damage to the economy. Many studies, as well as past experience, indicate that the longer the war lasts, the broader will be the impact on the economy. It is
also known that this connection between the length of the fighting and the economic damage might not be linear. And of course, the more the war widens to more
fronts, the greater will be the economic damage."

Do you have a forecast for the consequences of the war for economic growth?

"It’s too early to make a quantitative estimate of the effects on the growth of the economy in 2024 and 2025.
</item 74>

<item 75>
Palestine’s growing tech industry has been literally blown apart by Israel’s war on Hamas (TechCrunch, 2023-10-14T07:46:27+00:00)
Video evidence (and pictured above) posted on LinkedIn shows a blown-out building with the Mercy Corps sign.

“Who knows what’s going to happen. The offices are destroyed, the fiber lines are destroyed. The universities are destroyed. Three main universities in Gaza
that produce all the computer science grads are leveled. I don’t even know if people will ever be able to go back to Northern Gaza after what’s happening
today.The educational institutions that are there are gone,” Sturgill added.

He had been helping Palestinian tech startups raise capital in the West Bank and Gaza since January.

“Until now, there had been a pretty significant growth. A lot of companies in Saudi Arabia have been setting up back offices [in Palestine] for development for
all sorts of new companies and even apps that are now growing in the Gulf, because Saudi has been growing so quickly on the tech front. Nvidia, and other
international companies, has outsourcing operations in Palestine.
</item 75>

<item 76>
Palestine’s growing tech industry has been literally blown apart by Israel’s war on Hamas (TechCrunch, 2023-10-14T07:46:27+00:00)
Many of my friends lost their houses in the Rimal area. There is no wifi internet, we connect to the cellular data on our phones but it’s only 2G and it
connects for a few minutes then cuts off. We can only send Whatsapp messages. So we can’t really read news on social media. In the morning we saw these videos
from our friends who shared it on whatsapp but it takes FOREVER to download a video of a few seconds.”

Montauk said Awad had not responded to her in the past day.

Montauk, a former director of Gaza Sky Geeks, said: “Before this escalation, the Gaza tech scene was growing. I was just in Riyadh and met companies that hire
entire software development teams in Gaza. Upwork and other Silicon Valley companies are now hiring software engineers remotely from Gaza. In addition, some had
left to work abroad at companies like Google, Amazon, Qualtrics, etc.
</item 76>

<item 77>
India to be one of world's fastest growing economies over next decade (Zee Business, 2023-10-14T12:17:33+00:00)
The IMF. in its latest update. has said that India is one of the large emerging economies that has been doing better than expected.

The IMF said India has been doing better for a while now and that India is, in fact, one of the growth engines in the world economy at this point.

The IMF said important divergences are appearing. The slowdown is more pronounced in advanced economies than in emerging markets and developing economies. Among
the advanced economies, the US has been revised up, with resilient consumption and investment, while the euro area has been revised down, as tighter monetary
policy and the energy crisis took a toll.

There is divergence also among emerging markets and developing economies, with China facing growing headwinds, while Brazil, India. and Russia are revised up.

After two years of rapid economic growth in 2021 and 2022, the near-term economic outlook for India is for continued rapid expansion during 2023-24, underpinned
by strong growth in private consumption and investment, S&P Global Market Intelligence said in a recent update.
</item 77>

<item 78>
ASX set to rise ahead of inflation report after big tech lifts Wall Street (The Sydney Morning Herald, 2023-10-24T20:05:06+00:00)
Concerns about the conflict spreading more broadly have eased amid growing calls within Israel to rethink a ground invasion of Gaza because of fears about the
fate of some 200 hostages held there, the danger of retaliation by Hezbollah and the risk of Israeli military casualties. Tweet of the day Quote of the day “I
think when you get to those decisions, you can then sit on them for a while… or you can say let’s just deal with it [and] that’s what we have done today,” said
Magellan chairman Andrew Formica as the group’s chief executive stepped down abruptly amid the company’s efforts to turn around its performance.
</item 78>

<item 79>
EU fires urgent warning at Elon Musk’s X over illegal content and disinformation following Hamas attacks (TechCrunch, 2023-10-10T23:47:38+00:00)
This video certainly doesn't show a new air assault on Israel by Hamas militants, because it's actually from the video game Arma 3. pic.twitter.com/IcX7xs8QDp —
Shayan Sardarizadeh (@Shayan86) October 9, 2023

Last night, we saw a totally false claim about Israel bombing a church in Gaza go viral, thanks to multiple blue tick accounts repeating an unverified claim
that had no evidence to back it up. Musk has created a fundamental issue with Twitter's credibility in moments of crisis. https://t.co/T70G2oNDZH — Eliot
Higgins (@EliotHiggins) October 10, 2023

The problem for Musk is the DSA regulates how social media platforms and other services that carry user-generated content must respond to reports of illegal
content like terrorism.

It also puts legal obligation on larger platforms — including X — to mitigate risks from disinformation.
</item 79>

<item 80>
Israel thwarts Hamas on the financial battlefield (Globes English | Israel Business Arena, 2023-11-19T19:05:30+00:00)
However, IMPA’s goal, Ostrovitch-Levi explains, is not only to stop the individual raising of funds for terror financing, but the entire interrelated chain,
from the fund-raiser to the transferrer, and on through to the recipient. "We have the ability to build the intelligence scenario, synchronize all the sources
of information received, and delineate the money trail from abroad to Hamas. We’re interested not only in who is running the campaign, the association or
entity, but where the money is coming from, and where it’s going. We need to stop all of the elements in this network."

Ever since October 7, everyone has been discussing and analyzing the question of about the intelligence agencies, and why there was no warning. Where was IMPA
before?

"Hamas collects lots of money all the time, and the security agencies deter money transfers. There was no sudden increase in the raising of billions, and you
must also remember that most of the money is raised globally, not in Israel.
</item 80>

<item 81>
Meta has a moderation bias problem, not just a ‘bug,’ that’s suppressing Palestinian voices (TechCrunch, 2023-10-19T23:43:15+00:00)
“This was also a global issue that was fixed within a few hours. We understand people rely on these tools and we’re sorry to anyone who felt the impact of these
issues,” the post stated.

It’s unclear if this “bug” impacted accounts posting content unrelated to Gaza. Instagram users have posted screenshots showing that Stories about Palestine
have received significantly fewer views than other Stories posted on the same day, and allege that their view counts went back up when they posted content
unrelated to the conflict.

ofc IG’s hiding my stories about Palestine, y’all see the difference? lmaoaoaoao pic.twitter.com/1iYIIKBhtN — ༒︎ (@arxbprince) October 15, 2023

A user based in Egypt, who asked to stay anonymous for fear of harassment, said her posts usually get around 300 views, but when she started posting
pro-Palestine content after the Hamas attack earlier this month, her stories would only get one to two views.
</item 81>

<item 82>
After warning, the EU opens investigation into X over alleged disinformation (TechCrunch, 2023-10-13T00:38:56+00:00)
They must also clearly communicate their T&Cs to users and be able to demonstrate proper enforcement.

Larger platforms like X also have additional obligations to identify and mitigate systemic risks such as disinformation, gender-based violence or negative
effects on the exercise of fundamental rights.

Additionally, the regulation includes a “crisis response” mechanism (Article 36) which enables the Commission to adopt rapid-fire measures on larger platforms
in situations of “serious threat”, such as war.

Since Saturday’s attacks in Israel, posts identified as false have been spotted circulating on X — including, in one example, a clip that purported to show
Hamas missile attacks on Israel but was actually footage from a video game.

Meanwhile X’s ability to respond internally to reports of content problems have been drastically pared back after Musk’s takeover last year — which saw major
layoffs, including in content moderation and human rights as part of the new billionaire owner’s bid to improve the platform’s profitability.
</item 82>

<item 83>
Office rents in Israel stay firm - for now (Globes English | Israel Business Arena, 2023-12-03T15:15:32+00:00)
All the areas in Metula, Kiryat Shmona, etc. are not areas for offices" says Ben Zvi Klein.

Rents: "Property owners have not cut rents"

Property developer Miki Naimi, who is building the large office park near the Messubim Interchange, does not sound bothered. He says, "We are continuing to
progress. Real estate is not for a year. I am not afraid of the situation and the war will also end. We are currently in advanced talks with three companies
that will join us in Naimi Park.

"We have built 140,000 square meters out of 350,000 square meters and now we are developing another 140,000 square meters of office space with 100,000 square
meters of parking lots designed by MYS architects. Our location is the most central in the country, so I am not afraid to plan and build four more buildings".
</item 83>

<item 84>
How Chinese firm linked to repression of Uyghurs aids Israeli surveillance in West Bank (The Guardian, 2023-11-11T16:00:39+00:00)
“Even their family life and the sort of very mundane everyday actions suddenly become acts of resistance in the face of this ubiquitous surveillance apparatus
that underpins much of how apartheid is exacted on Palestinians,” Mahmoudi added.

In addition to the daily impact on Palestinian life that the vast surveillance network in the West Bank has had, there have been longer-term ramifications.
According to the report, Amnesty International’s Digital Verification Corps analyzed and verified the authenticity of 15 videos that showed Palestinians being
detained “where surveillance technologies appeared to have been used for registration, identification or recording”. In one instance, Israeli police posted a
video showing how they were able to identify a protester they had been monitoring through closed-circuit television (CCTV) cameras. They then showed that police
officers were able to pick the particular individual out of a crowd, according to Mahmoudi.

“In protests in particular, regardless of you being in a crowd, you’re subjected to potentially being picked out and identified and persecuted,” he said.
</item 84>

<item 85>
Dissecting impact of Israel-Hamas conflict on markets  (Business Line, 2023-10-14T15:20:36+00:00)
The world can ill-afford another full-fledged war, when economies are already battling high inflation and interest rates, an ongoing Russia-Ukraine war and now,
a slowing China. This is precisely why many countries are trying to restrict any escalation in the ongoing Israel-Hamas conflict. The non-escaltion of the
current hostilities seems to be the base case presumed by the Indian stock market presently, going by the market movement in the last week.

The US treasury secretary also stated that the current conflict is not likely to significantly impact global economic outlook. History too shows that the these
conflicts tend to have limited impact on markets. We studied the history of conflicts between Israel and Hamas, and found that these tend to have limited impact
on global financial markets, across crude oil, US 10-year yields, US equities and market volatility (see charts).

However, as far as trade goes, there may be some impact. In 2022-23, Israel’s share in exports from India stood at 1.87 per cent.
</item 85>

<item 86>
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
</item 86>

<item 87>
Israel's prince of public diplomacy (Globes English | Israel Business Arena, 2023-12-03T12:50:26+00:00)
George Galloway got up and walked out

Levy was born and raised in England and attended a private school in North London in an area with a large Jewish population. He has always taken an interest in
news and current affairs and a student was active in the world of debating, including tournaments. "It would not be an exaggeration to say that I would sit in
the bath reading The Economist. Arguing and opposing incorrect positions has always been one of my great hobbies. Alongside this, I grew up with a strong
awareness of the importance of the State of Israel and its historical role in the history of our people. I have often had to explain Israel over the years."

The UK is currently in the headlines over anti-Israel and pro-Palestinian demonstrations and antisemitism. Did you encounter antisemitism in your childhood
there?

"I did not personally experience antisemitism but I was exposed to it during debates and every time there was a round of fighting I found myself defending
Israel's position."
</item 87>

<item 88>
How Chinese firm linked to repression of Uyghurs aids Israeli surveillance in West Bank (The Guardian, 2023-11-11T16:00:39+00:00)
“These technologies are being used in profoundly problematic ways when it comes to human rights.”
</item 88>

<item 89>
Israel's defense undone by reliance on technology (Globes English | Israel Business Arena, 2023-11-05T13:35:33+00:00)
It may be a relatively simple effort, like waking the troops up at 4:00 am, placing them position, and putting an aircraft in the air for a few hours. You don’t
even need pilots - unmanned aircraft operators are enough. There’s no need to mobilize reserves or convene a cabinet. Every commander is allowed to give
instructions to those under him - if that would have happened, everything would be different.

"This is exactly the same type of failure that was at the basis of Israeli thinking at the outbreak of the Yom Kippur War," Eiland continues. "After information
was gathered that indicated the intentions of the Egyptians and Syrians to launch an attack, they decided not to mobilize reserves because the cost was high.
But why didn't they order the regular army to get ready? They thought the chance of war breaking out was low, they thought it was an exercise, but they didn't
calculate the potential damage, they didn't imagine how serious the extreme scenario could be."
</item 89>

<item 90>
Israel's defense undone by reliance on technology (Globes English | Israel Business Arena, 2023-11-05T13:35:33+00:00)
"Despite the clear threat posed by Gaza, the decision makers preferred to avoid a policy that would mean returning a large part of the country's population to
the reality of air raids and disrupted daily routines. The bottom line: the Iron Dome did not change the essential strategic situation; as firepower from the
Gaza Strip developed, so did the terrorist organizations’ ability to control daily life in Israel’s hinterland, hold it hostage, and restrain Israel from taking
proactive measures against them."

"Why didn't the relative success of the Iron Dome translate into the even more important strategic achievement of restoring Israel's freedom of action against
Hamas in the Strip?" asks Ortal rhetorically, and names several factors. "The first, like any other operational system, Iron Dome is also not perfect. The enemy
studies it and develops its own challenges against it, and the decision makers recognized the fact that the State of Israel is not hermetically protected.
Second, the enormous cost involved in deploying and operating [Iron Dome] batteries significantly impedes a policy based on continuous rounds of violence.
</item 90>

<item 91>
Sources: Palo Alto in advanced talks to buy Talon and Dig in a $1B security sweep (TechCrunch, 2023-09-26T22:43:47+00:00)
The deals underscore some key trends playing out in the cybersecurity industry right now.

First and foremost, security continues to be a huge priority for enterprises and smaller businesses.

A McKinsey report from last year notes that breaches are on track to collectively cost $10.5 trillion annually by 2025, a 300% increase on 2015 figures. While a
lot of companies have clamped down on spending and IT budgets over the last couple years, security is one area where they have returned to spending even when
other categories have remained frozen or constrained.

“For end customers, security is still a big business risk, so budgets are back in action and we’re seeing sales picking up in Q3 and Q4,” one source said.
“Security companies will want to tap into this opportunity aggressively.”

Second, cybersecurity remains a moving target. Malicious hackers are turning to technologies like AI to break into networks, so, as smaller startups come up
with new cyber techniques themselves, they become acquisition targets for larger companies looking to stay ahead of the curve.
</item 91>

<item 92>
How Chinese firm linked to repression of Uyghurs aids Israeli surveillance in West Bank (The Guardian, 2023-11-11T16:00:39+00:00)
Amnesty surveyed two West Bank neighborhoods, East Jerusalem and Hebron, where Israeli settlers have set up homes in violation of international law, and found
that facial-recognition systems “are providing the Israeli authorities with powerful new tools for curbing freedom of movement … adding further layers of
technological sophistication to the system of apartheid that Israel is imposing on Palestinians”.

The Amnesty report identified dozens of Hikvision devices in the old city in East Jerusalem, nearly 40 of which were found on security infrastructure and
illegal settlements in the Silwan neigborhood. The devices were “operated by Israeli police and by private settlers” and were “mounted to military
infrastructures and residential areas in and around the old city of East Jerusalem, in particular Damascus Gate, the Armenian quarter, the Muslim quarter, and
Silwan”.

The report is newly relevant in the weeks after the 7 October Hamas attacks that the Israeli government said killed 1,400 people.
</item 92>

<item 93>
People are turning to Snap Map for firsthand perspectives from Gaza (TechCrunch, 2023-11-03T17:24:18+00:00)
The submission guidelines say that the company looks for “Snaps that provide a window into everyday life.”

Users are also turning to Snapchat for information about Gaza as accusations of shadowbanning Palestinian content fuel distrust in platforms like Instagram and
Facebook. Meta’s policies aren’t dissimilar to Snap’s Community Guidelines, which prohibit pornographic content, content that advocates or advances terrorism
and content that portrays gratuitous or graphic violence. Allegations of censorship against Snapchat aren’t as frequent as they are against Meta’s platforms,
but many users are still urging others to screen record Stories posted from Gaza in case they are taken down.

Some are also concerned that internet access in Gaza, which was partially restored after Israel imposed a communications blackout, will be cut again. TikTok
creator divergentredhed posted that she watched the blackout happen in real time on Snapchat.

“Right there in Gaza it was like a hotspot of Snapchat Stories. It was yellow and green and red … all of it just went dark. The entire Gaza Strip went dark
before my very eyes,” she said.
</item 93>

<item 94>
Israeli girl spends 9th birthday in 'tunnels of Gaza,' with 'no friends, 'no light,' says distraught father (FOX News - Lifestyle, 2023-11-17T09:00:48+00:00)
Hand expressed hope that the billboards going on display in Times Square on his daughter’s birthday, and then around the U.S., will remind Americans of the
ongoing terror and antisemitism suffered by Israeli families — and do so in a medium that can't be defaced or removed from public view amid ongoing anti-Israeli
hatred.

"The great thing about these billboards is that these — I don’t know what to call these people — won’t be able to rip down the images," Hand said.

CLICK HERE TO SIGN UP FOR OUR LIFESTYLE NEWSLETTER

"That’s the one thing I can’t understand. That they, children and the babies — they’ve been taken away, they’re kidnapped, they’re lost to us. And you know,
just trying to make awareness, and they’re ripping them off with glee, with happiness."

Minutes later, Hand and Levy were standing outside the synagogue, looking at posters of Israeli kidnap victims mounted on a fence in Midtown Manhattan.
</item 94>

<item 95>
Israel's defense undone by reliance on technology (Globes English | Israel Business Arena, 2023-11-05T13:35:33+00:00)
None of the authorities ever took the risk of relying on advanced technologies."

The fence that, until October 7, separated Israel and the Gaza Strip was completed in December 2021, 60 years after construction of the Berlin Wall began. It
was intended to protect against a major security threat, but in practice it was much leaner than that. The fence was almost unmanned by soldiers, and relied
mainly on sensors, above and below ground, surveillance cameras, and vehicle patrols. And, of course, there was no surrounding minefield.

After Operation Protective Edge in 2014 revealed that Hamas forces were able to penetrate the Gaza border settlements at several points via underground tunnels,
it was decided in 2016 to build a defense line focused on this threat called "the anti-tunnel barrier" that would replace the existing fence.
</item 95>

<item 96>
Sex, Signal messages, and sabotaging FTX's code: SBF execs and Bahamas roommates tell all in court (Cnbc | World Business News Leader,
2023-10-06T20:17:00+00:00)
In June 2022, he submitted a report to Bankman-Fried on Signal that showed $8 billion in customer money held in an internal database tracking the cash wired to
an Alameda account called "fiat at ftx.com" was missing. Yedidia said he and Bankman-Fried spoke about it at the pickleball court at the resort in Nassau,
Bahamas. He asked his boss if things were OK. He was concerned because it "seemed like a lot of money" from FTX customers was at risk. "Sam said, we were
bulletproof last year. We aren't bulletproof this year," Yedidia testified. Yedidia said he asked when they would be bulletproof again. Bankman-Fried said he
wasn't sure, but it may be six months to three years. Yedidia said Bankman-Fried appeared "worried or nervous," which he said was atypical.
</item 96>

<item 97>
Psagot worth 80% less since Rani Zim bought it (Globes English | Israel Business Arena, 2023-11-05T13:10:32+00:00)
Psagot doesn’t specialize in long-term savings, in which most of the money is invested outside Israel, but mainly in investment in the local market, in products
such as portfolio management, mutual funds, and a little brokerage. These are investment channels that are very vulnerable when Israel takes a hit. Finally, the
war that broke out on October 7 was a blow to the finance industry, certainly in the short term."

Now, Group Psagot is setting out to raise NIS 220 million debt, to be secured by the company’s shares in subsidiary Psagot Investment House. To that end, the
company’s management has held meetings in the past few days with several financial institutions, to present to them the investment house’s activities and
business plans. The sum that Group Psagot seeks to raise is intended both to cover the balance of its debt to Mizrahi Tefahot Bank, and to replace NIS 120
million in marketable bonds due for redemption in the coming eighteen months.
</item 97>

<item 98>
Israeli girl spends 9th birthday in 'tunnels of Gaza,' with 'no friends, 'no light,' says distraught father (FOX News - Lifestyle, 2023-11-17T09:00:48+00:00)
So it's absolutely confirmed that she was taken away by the terrorists and is in the tunnels of Gaza now."

Emily and the others in the family she was staying with hid, like many of the hostages taken from homes, in the household bomb shelters common in Israel.
They're designed to protect Israeli citizens from frequent missile attacks.

Officials told Hand "in all probability she's in Gaza because there was no blood in the bomb shelter and there was no blood in the house that matched Emily's
DNA," he said.

Life has been almost unbearable for him since that day.

Hand was described as "fragile" by one person working with family members of the Israeli hostages.

Hand spoke to Fox News Digital beside Michael Levy, whose brother Or was also taken hostage by terrorists.

Hand said he's lost about 18 pounds since his little girl was taken hostage on Oct. 7.

They were accompanied by Israeli mental health expert Dr. Ofrit Shapira-Berman.
</item 98>

<item 99>
How Chinese firm linked to repression of Uyghurs aids Israeli surveillance in West Bank (The Guardian, 2023-11-11T16:00:39+00:00)
Amnesty could not confirm definitively that facial recognition had been activated in all the products identified, but investigators said they were “concerned”
the cameras “are potentially being used together with facial recognition tools”. Amnesty investigators said the cameras are at high risk of being connected to
Mabat 2000, an Israeli police-run facial-recognition surveillance network that spans the entire city of East Jerusalem. The vast surveillance system “enables
Israeli authorities to identify protesters and keep Palestinians under constant observation, even as they go about their ordinary daily activities”.

Ultimately, Palestinians “don’t need to see” that the cameras are employing facial recognition to “know that they are being watched at every turn”, said Matthew
Mahmoudi, an Amnesty International researcher on AI and human rights. Their fears are not unfounded. In 2021, the Washington Post revealed the existence of a
vast database called Wolf Pack, which contained images of and all the information available on all 3 million Palestinians in the West Bank.
</item 99>

<item 100>
How Chinese firm linked to repression of Uyghurs aids Israeli surveillance in West Bank (The Guardian, 2023-11-11T16:00:39+00:00)
Since then, settlers have escalated their violence against West Bank Palestinians and the Israeli army has conducted raids in West Bank cities and refugee
camps.

Hikvision has marketed facial-recognition features that would, it claimed, automatically detect Uyghur people. It has also advertised features meant to discern
any person’s ethnicity, age and race based on an image of their face. The Guardian first reported that Hikvision enabled police clients to set up alarms for
when cameras detect any type of protest activity such as “gathering crowds to disrupt order in public places”, “unlawful assembly, procession, demonstration”
and threats to “petition”.

Hikvision did not respond to Amnesty’s report on the use of its products , nor did the company provide an on-the-record response in time for publication. But
Hikvision previously told the Guardian that it “has strictly followed all applicable laws and regulations in the UK and all countries where we operate to ensure
complete compliance.
</item 100>

<item 101>
Israel's defense undone by reliance on technology (Globes English | Israel Business Arena, 2023-11-05T13:35:33+00:00)
Matania explains that the IDF has always advocated technological advancement as part of a concept that values quality over quantity. "This existed even during
[Israel’s first Prime Minster David] Ben-Gurion’s time, because it was clear that we could not defeat the enemy in terms of quantity, and it also integrated
well with saving human lives - an important pillar in the security concept - but at that time, innovation was expressed in tactical issues. After the Yom Kippur
War, Israel pulled strongly in the direction of building military technological superiority, and this integrated well with the Israeli economy, which was
gradually opening up to the world, and the computer revolution.

This effort bore fruit as early as 1982, when we proved to the whole world that we could destroy most of the Syrian surface-to-air missile array using
precision-guided weaponry. Israel's security concept was updated by Dan Meridor and Lt. Col.
</item 101>

<item 102>
Israel's defense undone by reliance on technology (Globes English | Israel Business Arena, 2023-11-05T13:35:33+00:00)
With the fence as protection, manned deployment for Gaza border settlements was cancelled, (in any case, these had been reduced immediately after Operation
Protective Edge), units deployed in the area were reduced, replaced with cameras and other electronic means.

"When relying on technology, the expectation is that it will warn of the dangers and threats," Barnea says. "When the thinking is that you don't need soldiers
because there are monitors, you expect in advance that you will receive the warning about the threat via the technological means and no one imagines a situation
in which the observation array would be neutralized. On the contrary, it is seen as invulnerable. The problem begins when the enemy is also exposed to these
means: RCWS are great, they are important and cost millions, but they are visible to everyone, and everyone knows where they are. Once you begin believing that
the fence will stop all the relevant threats, you think even half a battalion on standby is enough.
</item 102>

<item 103>
Israel's defense undone by reliance on technology (Globes English | Israel Business Arena, 2023-11-05T13:35:33+00:00)
It provides a sense of personal security that will allow this beautiful region to continue to grow."

"The concept underlying the construction of an advanced technology fence relates to the Second Lebanon War, when Hezbollah surmounted a high fence with a
ladder," says Yehoshua Kalisky , senior researcher at Tel Aviv University's Institute for National Security Studies (INSS). "This was the reference scenario.
There was no thought that they would use aircraft here to cross it or that they would come with a heavy machinery, and simply breach it."

The illusion of superiority

On the morning of Saturday, October 7, the above-ground section of the barrier turned out to be completely insubstantial, as was its fundamental concept of
defense. Using drones easily purchased on the Internet, Hamas disabled both the cameras transmitting images to control room monitors in real time, and the (See
and Fire) long distance stationary remote controlled weapon stations (RCWS).
</item 103>

<item 104>
How Chinese firm linked to repression of Uyghurs aids Israeli surveillance in West Bank (The Guardian, 2023-11-11T16:00:39+00:00)
In the occupied Palestinian territories, there are cameras everywhere. In Silwan, in occupied East Jerusalem, residents say cameras were installed by Israeli
police up and down their streets, peering into their homes. One resident named Sara said she and her family “could be detected as if the cameras were just in
our house … we couldn’t feel at home in our own house and had to be fully dressed all the time.”

Surveillance cameras now cover the Damascus Gate, the main entrance into the old city of Jerusalem and one of the only public areas for Palestinians to gather
socially and hold demonstrations. It’s at that gate that “Palestinians are being watched and assessed at all times”, according to an Amnesty International
report, Automated Apartheid. These cameras have created a chilling effect on not just the ability to protest but also on the daily lives of Palestinians who
live under occupation, according to Amnesty investigators. The organization had previously concluded that Israel has established a system of apartheid against
Palestinians.
</item 104>

<item 105>
WebSummit derailed by founder’s public fight with those supporting Israel in Hamas conflict (TechCrunch, 2023-10-16T21:14:56+00:00)
You could’ve taken a more nuanced one, condemning these atrocities and calling for restraint. That would’ve been acceptable,” wrote David Marcus, the longtime
fintech entrepreneur and Meta executive, in a tweet yesterday. “You chose to support terrorists. As such I’ll never attend/sponsor/speak at any of your events
again.”

“Will refuse to work with anyone who speaks at this conference in Qatar for the rest of my career,” chimed in Keith Rabois, the Founders Fund partner and
entrepreneur.

Ori Goshen, the co-founder and co-CEO of AI21 Labs, announced on LinkedIn that he would no longer be giving a keynote at Web Summit.

“It’s bad enough that summit CEO Paddy Cosgrave didn’t see fit to express horror at the sickening atrocities committed by Hamas on October 7th,” he said. “But
as immoral as that is, Paddy Cosgrave chose to not only ignore these but instead post something against the policies of the Israeli government.
</item 105>

<item 106>
Meta says it’s prioritizing livestreaming checks during Israel-Hamas war (TechCrunch, 2023-10-13T12:43:45+00:00)
Penalties for failing to comply with the pan-EU regulation can reach as high as 6% of global annual turnover — which, in Meta’s case, could run to multiple
billions.

The social media giant is not alone in being warned by the bloc over content concerns attached to the Israel-Hamas war: Elon Musk’s X has been singled out for
even greater attention here — with the bloc issuing both an “urgent” warning earlier this week and following that with a formal request for information about
its compliance approach.

TikTok has also received a warning from the EU about DSA content risks related to the conflict.

This report was updated with details about the operational timeline for the DSA crisis response mechanism coming into operation
</item 106>

<item 107>
If your startup doesn’t seem impossible at first, it’s not hard enough (TechCrunch, 2023-11-03T19:05:30+00:00)
Although the situation remains precarious, connectivity eventually was partially restored. There are indications that the U.S. government is putting pressure on
Israel to restore internet connectivity in Gaza.

Meanwhile in India, Apple has notified several prominent Indian lawmakers and journalists of potential state-sponsored attacks on their iPhones, just months
ahead of the country’s general elections. The individuals targeted include opposition leader Rahul Gandhi, key Congress party figure Shashi Tharoor, and leaders
from several other influential political parties.

Atlassian issued a warning about a critical security flaw that could result in significant data loss for its customers. Notably, this product was recently the
target of Chinese state-sponsored hackers. Atlassian has not yet detailed how the flaw can lead to data loss but has urged customers to patch against the flaw
immediately.

There’s more:

About flippin’ time, too: Apple has recently fixed a longstanding vulnerability in its iOS software that undermined a privacy feature. Security researchers
found that the feature, introduced in iOS 14, was not working as intended.
</item 107>

<item 108>
Meta says it’s prioritizing livestreaming checks during Israel-Hamas war (TechCrunch, 2023-10-13T12:43:45+00:00)
Following a content moderation warning from European Union regulators earlier this week, Meta has published an overview of how its responding to risks on its
social media platforms stemming from the Israel-Hamas war.

Its blog post covers what it frames as “ongoing efforts”, with some existing policies and tools for users rehashed. But the company confirms it’s made some
changes in light of fast moving events in Israel and Gaza.

These include what it says is a temporary expansion of its Violence and Incitement policy in order to prioritize the safety of Israelis kidnapped by Hamas.

Under this change Meta says it will be removing content that “clearly identifies hostages when we’re made aware of it, even if it’s being done to condemn or
raise awareness of their situation”. “We are allowing content with blurred images of the victims but, in line with standards established by the Geneva
Convention, we will prioritize the safety and privacy of kidnapping victims if we are unsure or unable to make a clear assessment,” it added.
</item 108>

<item 109>
Israel's prince of public diplomacy (Globes English | Israel Business Arena, 2023-12-03T12:50:26+00:00)
"I look at what is happening on campuses around the world and tear my hair out, because I was there 10 years ago and tried to warn about the connection between
antisemitism and anti-Zionism, how deep-rooted the hatred against Israel actually is and how many Jews are harmed by this blind hatred."

In 2014, on completing his master's degree in international relations at the University of Cambridge, Levy found himself at the crossroads that led him to
Israel: "One option was to study law and work as a lawyer in London, and the other option was to go on a Zionist adventure. That summer I was on the March of
the Living and I remember myself standing wrapped in a flag and crying, realizing that a decision had been made. I decided that I was immigrating to Israel and
enlisting in the army at the age of 23."

The decision was made just as Operation Protective Edge (2014) began. "I wanted to enlist to help in the war. It was the scariest experience in my life.
</item 109>

<item 110>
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
</item 110>

<item 111>
Israel thwarts Hamas on the financial battlefield (Globes English | Israel Business Arena, 2023-11-19T19:05:30+00:00)
The hundreds of millions of dollars that Hamas receives have been accumulating for years. We had no possibility of seeing a spike in fundraising towards October
7."

"We understand the west is next"

IMPA is not alone in the fight against terror financing. Three days after the start of the war, Andrea Gacki, Director of the US Treasury Department's Financial
Crimes Enforcement Network (FinCEN) contacted Ostrovitch-Levi to request a meeting. The two met at virtually the same time President Joe Biden met with the
families of the hostages. "She put herself and the entity she heads, one of the most powerful financial intelligence agencies in the world, at our disposal. She
said, 'Whatever you want or need, just say the word'".

Gacki has kept her promise. "Since that day, we’ve received an unprecedented flow of financial intelligence from the US, unlike anything seen before.
</item 111>

<item 112>
Israel thwarts Hamas on the financial battlefield (Globes English | Israel Business Arena, 2023-11-19T19:05:30+00:00)
"Qatar transferred suitcases of cash to Gaza through Israel. Everyone knows this. This money allegedly went to pay salaries and civilian needs (education,
health, infrastructure), and therefore Israel transferred it, so it’s incorrect to say that it all went to fund terrorism."

From money-changers to chocolate

How have these billions reached the Gaza street, and Hamas over the years? There are quite a few methods, including cryptocurrencies and trade. But the main and
easiest method for money transfer to Gaza is hawala.

Ostrovitch-Levi explains, "Most of the money does not reach Gaza physically through the border crossings, but via hawala, a financial channel that is based on
trust and connections, and enables the transfer and exchange of funds between countries, without the cash physically passing through them. It’s a channel for
transferring the funds raised in other countries. In Gaza there are all sorts of wealthy individuals who can transfer large amounts in cash to Hamas upon
receiving request from entities abroad."

How does the method work?
</item 112>

<item 113>
Sources: Palo Alto in advanced talks to buy Talon and Dig in a $1B security sweep (TechCrunch, 2023-09-26T22:43:47+00:00)
Talon has raised around $143 million, and Dig has raised only around $45 million. Respectively, their investors include Entrée Capital, Evolution Equity and
LightSpeed; and Signal Fire, Okta, CrowdStrike, Samsung and Felicis. The two share common investors, too: the cybersecurity specialist investors Team8 and
Cyverse Capital.

From what I understand, Palo Alto approached both startups proactively: neither was in the market to be acquired.

Palo Alto Networks and Dig declined to comment for this story; Talon has yet to respond to us. But multiple sources close to the deal contacted by TechCrunch
have confirmed the prices and said that the negotiations are in an advanced phase — although not closed.

For another steer on the deals in progress, Israeli publication Calcalist has in the past week reported on both of the deals with the same figures we’ve been
hearing (here and here).

The deals underscore some key trends playing out in the cybersecurity industry right now.
</item 113>

<item 114>
Israel thwarts Hamas on the financial battlefield (Globes English | Israel Business Arena, 2023-11-19T19:05:30+00:00)
RELATED ARTICLES Tech experts battle to shut down Gaza financial pipeline

"Overnight, we started receiving hundreds of reports about unusual activity by customers of financial institutions in the State of Israel," she says. Before
October 7, IMPA received about 100 reports a day dealing with terror financing. That number jumped to about 1,000. "There is a 900% increase in reports on
terror financing, and we don't waste time, everything happens very, very quickly. As we receive the information, we simultaneously pass it on to the operational
professionals who locate the money pipelines, and block them. Some information will not necessarily lead to terror financing, but we don’t have time to waste.
Bank CEOs call and draw our attention to the information they convey to us that warrants special attention."

Has information from banks and financial institutions led to blocking the money pipeline for terrorism?

"There was very high-quality intelligence that we passed on to the security agencies. We don't always know the results."
</item 114>

<item 115>
How Chinese firm linked to repression of Uyghurs aids Israeli surveillance in West Bank (The Guardian, 2023-11-11T16:00:39+00:00)
The organization had previously concluded that Israel has established a system of apartheid against Palestinians.

Among the vendors behind these surveillance cameras is a company that has been accused of aiding what the US has categorized as a genocide: Hikvision. Based in
Hangzhou, China, the company is one of the world’s largest makers of video surveillance equipment. Already infamous among international human rights groups, it
has been blacklisted by the US and identified by the UK as a security threat for being complicit in China’s repression of the Uyghur ethnic minority.

The presence of Hikvision cameras in the West Bank was first revealed in the May report by Amnesty, which documented facial-recognition and surveillance-camera
technology that the human rights organization concluded is being used to reinforce Israel’s occupation of the West Bank in an act of “digital repression”.
</item 115>

<item 116>
Israel's defense undone by reliance on technology (Globes English | Israel Business Arena, 2023-11-05T13:35:33+00:00)
On Saturday, October 7, for example, suspicious movement in Gaza convinced the Shin Bet head to send a special team to the southern border, but he was unable to
convince the top IDF echelons to prepare accordingly. To handle those weak signals, Eiland claims, one must use "scenario theory", meaning, taking into account
scenarios that have a low probability of occurring, but with devastating results should they occur, and the simple way to prepare for them.

Eiland explains: "You detect certain noises on Friday night, but conclude that the probability of an attack is low, let's say only 10%. Those who act only on
the probability do not consider the question: if this attack happens - will you be able to live with yourself for eliminating this threat? There’s also a third
consideration, which is ease of effort: what is the effort required of me to prepare for this unlikely but dangerous scenario?
</item 116>

<item 117>
"There are no sacred numbers" (Globes English | Israel Business Arena, 2023-10-12T18:50:29+00:00)
We have a great deal of information about loss of growth and product in various episodes in the past, such as the Yom Kippur War, the Lebanon War, two
intifadas, various military operations, and the Covid pandemic.

"We see this is a completely different episode, however. This is a new situation that has no precedent as far as the damage to the economy is concerned. There’s
a whole spectrum of possible scenarios, from a short war on the southern front only, to the nightmare scenario of a prolonged war with additional sectors
involved. We are only in the fifth day of the war, and it’s to be hoped that the picture will start to become clearer."

Which industries will be hit by the war?

"A substantial decline can be expected in private consumption, particularly of services. This is not just because of the damage to output and income, but also
for psychological reasons. Distress, uncertainty, the possibility of prolonged reserve duty by some of the public - all these things will affect consumer
sentiment.
</item 117>

<item 118>
'Too big to fail' Egypt faces economic crisis but has an anti-Gaza refugee policy. Israel and the U.S. hope that will change (Fortune,
2023-10-22T15:15:47+00:00)
Israel has suggested they could be moved to tent camps in the Sinai Peninsula — funded by the United Nations and the US — and then returned once military
operations end, said the people. It’s unclear if Israel has put the idea directly to Egypt.

“Clearly the hope on Israel and the US’s side had been that Egypt would accept economic incentives, at a time when it is suffering an economic crisis, to allow
Gazans into Egypt,” said Mirette Mabrouk, director of the Egypt program at the Washington-based Middle East Institute.

Yet “there is little to no constituency for going against decades of policy on not allowing Palestinian displacement,” she said, while the inducements “might
wind up becoming a political liability, especially in an election year.”

All the same, multiple economists, bankers and investors Bloomberg spoke with this month in Morocco during annual meetings of the International Monetary Fund
and the World Bank saw Egypt as likely to receive some economic backing, whatever its refugee stance.
</item 118>

<item 119>
Office rents in Israel stay firm - for now (Globes English | Israel Business Arena, 2023-12-03T15:15:32+00:00)
After Covid, there was talk about what would happen and whether people would return to work and in the end everyone returned to work from the office. I am
optimistic about the office market in the future."

Published by Globes, Israel business news - en.globes.co.il - on December 3, 2023.

© Copyright of Globes Publisher Itonut (1983) Ltd., 2023.
</item 119>

<item 120>
Israel's defense undone by reliance on technology (Globes English | Israel Business Arena, 2023-11-05T13:35:33+00:00)
The Berlin Wall was built in 1961 as a standard wire and concrete fence to make it difficult for East German residents to escape to freedom in the West. By the
end of the 1970s, its fourth generation already included a 127 km long electrified fence, a strip of land made of sharp metal nails, a closely-packed row of
watchtowers, a patrol road, an intrusion-tracking dirt road, guard dogs, deep trenches anti-vehicle trenches, and two layers of concrete walls. "The fence was
initially quite weak, so it was decided to place guards every few meters on top of the wall," Dr. Avner Barnea, a former Shin Bet senior officer and lecturer on
intelligence and national security, and business intelligence at Bar-Ilan University, tells "Globes." "But until they mined the area, they didn't really succeed
in preventing escapees. These low-tech solutions made all the difference. None of the authorities ever took the risk of relying on advanced technologies."
</item 120>

<item 121>
Psagot worth 80% less since Rani Zim bought it (Globes English | Israel Business Arena, 2023-11-05T13:10:32+00:00)
Immediately after acquiring Psagot’s business (which mainly consisted of management of mutual funds and customer portfolios) Zim told "Globes": "Our headline at
Psagot is to restore its former glory. We haven’t come to make a killing in one or two years, and I don’t want to start selling the business on to other
entities… we’ll invest in the people, in the activity, in the organization, in the market, and we’ll form collaborations with many entities in the economy. We
want to bring new activities and a different aroma to the market."

But, as reported six months ago, Zim has started to look for someone to buy his entire stake in the investment house, or at least part of it. One of the names
mentioned in the press is that of Group Psagot CEO Yaniv Bender, who currently holds 7.4% of the company, as someone who could participate in such an
acquisition.
</item 121>

<item 122>
Palestine’s growing tech industry has been literally blown apart by Israel’s war on Hamas (TechCrunch, 2023-10-14T07:46:27+00:00)
His co-founder, Raya Fatayer, is in Ramallah, staying at home with her baby and husband, not able to travel.

“Our fellow entrepreneurs in Gaza had their homes demolished by air strikes, some we can’t even reach anymore since the electricity is out and they have no
power,” he said. “Dealing with the situation while trying our best to move forward with our work is a daily challenge.”

He said this outbreak of hostilities with Israel is clearly different: “Before, every time Gaza faced air strikes, we knew that certain areas were almost safe.
Clearly today, nobody is safe.”

(This piece was later edited to include relevant information about the attacks by Hamas).
</item 122>

<item 123>
Israel's defense undone by reliance on technology (Globes English | Israel Business Arena, 2023-11-05T13:35:33+00:00)
Published by Globes, Israel business news - en.globes.co.il - on November 5, 2023.

© Copyright of Globes Publisher Itonut (1983) Ltd., 2023.
</item 123>

<item 124>
People are turning to Snap Map for firsthand perspectives from Gaza (TechCrunch, 2023-11-03T17:24:18+00:00)
The world is watching the humanitarian crisis in Gaza unfold in real time through firsthand accounts documented on, of all places, Snapchat.

Israel has retaliated against Hamas’ October 7 attack with unprecedented force against the Palestinian territory, claiming over 9,000 Palestinian lives
according to Gaza Health Ministry numbers reported by the Associated Press.

The Committee to Protect Journalists reports that at least 30 journalists have been killed since Israel’s bombardment and total blockade of the region began,
and journalists in Gaza say that without consistent access to food, water and power, it’s becoming “impossible” to continue reporting. Misinformation about the
escalating violence is rampant on social media.

Amid calls for a ceasefire, TikTok and X (formerly Twitter) users are urging followers to view the devastation of Gaza for themselves on Snap Maps, which has
displayed hot spots throughout northern Gaza since the Israeli airstrikes started last month. You don’t need an account to view Snap Map — the desktop version
of the map is publicly accessible.
</item 124>

<item 125>
"There are no sacred numbers" (Globes English | Israel Business Arena, 2023-10-12T18:50:29+00:00)
How can this larger deficit be financed?

"It’s reasonable to argue that besides the hope of financing part of the deficit through aid from the US (President Biden approved $8 billion military aid this
week, H. S.), and that will happen, it’s permissible for a country at war to raise its fiscal deficit by what is seen as the right amount. This is in order to
ensure that the economy functions properly, to carry out rehabilitation actions, and to prepare for recovery and a return to growth in the near future."

How high should the deficit go?

"I mean a deficit of 3% of GDP, or 5%, or 8% - there are no sacred numbers. As was said during the Covid pandemic, the state has to do whatever it takes to
achieve these goals. Nevertheless, it’s important to make sure that the growth in expenditure and in the deficit is temporary, until economic activity gets back
to normal.
</item 125>

<item 126>
Israel's defense undone by reliance on technology (Globes English | Israel Business Arena, 2023-11-05T13:35:33+00:00)
Giora Eiland, held a series of lectures for senior officers on the reasons for the strategic surprise that fell on the IDF in the Yom Kippur War. "Not one of
the officers imagined that 50 years after that mistake, it would repeat itself in exactly the same way," he tells Globes.

The strategic surprise that hit the State of Israel about four weeks ago bears similar characteristics to the Japanese attack on the US naval base at Pearl
Harbor in 1941; to the Argentine surprise attack on Britain's Falkland Islands in 1982; the Al-Qaeda attack on the United States on September 11, 2001; and to
the spread of ISIS throughout the Middle East in 2014.

In fact, Barnea claims, despite the technological progress and sophistication, intelligence officials are questioning whether there really is a trend towards
improvement of early detection and thwarting of strategic threats.
</item 126>

<item 127>
"There are no sacred numbers" (Globes English | Israel Business Arena, 2023-10-12T18:50:29+00:00)
"As for cutting the interest rate, it’s too early to consider that. The current interest rate is at the right level for the state of the economy, and together
with the policy on exchange rates, it contributes to ensuring financial stability," Leiderman concludes.

Published by Globes, Israel business news - en.globes.co.il - on October 12, 2023.

© Copyright of Globes Publisher Itonut (1983) Ltd., 2023.
</item 127>

<item 128>
Israel's prince of public diplomacy (Globes English | Israel Business Arena, 2023-12-03T12:50:26+00:00)
"I was asked twice, in Ireland and by the Voice of America, why Hamas had been begging for five weeks to return hostages and we were only now bowing to US
pressure to take back our children. I was interviewed by Piers Morgan in London who is very confrontational, who spoke to me about pictures from Gaza and said
'this the most shocking thing I have ever seen.' And I told him Piers, 'the most shocking thing we have seen in our lives was the slaughter on October 7.' Then
he answered 'you are right.'"

From questions like these, do you get the feeling that everyone in the world hates us and they are all anti-Semites?

"It's not true that everyone hates us and they are all anti-Semites. We enjoy a great deal of support in the world. People understand that what happened on
October 7 crossed a line with atrocities that cannot be repeated and for which there can be no excuse.
</item 128>

<item 129>
&#039;Massive intel failure by Mossad&#039;: Hamas&#039; surprise attack on Israel shocks internet (Business Today | Latest Stock Market And Economy News India,
2023-10-07T15:37:43+00:00)
The second objective, at the same time, is to exact an… pic.twitter.com/MzKs7tfv4M — Benjamin Netanyahu - בנימין נתניהו (@netanyahu) October 7, 2023

Reacting to this, however, a user said that knowing the proficiency of the Mossad he found the idea of a "surprise attack" to be a willing lie.

Well, you got the war you wanted Beni...at what cost of Israeli lives you don't care. Knowing the proficiency of the Mossad I find the idea of a "surprise
attack"to be a willing lie on your side of this. https://t.co/35qRvgBJt2 — timm (@timmainsson) October 7, 2023

Ben Muasya, a journalist, said that Mossad is overrated.
</item 129>

<item 130>
Israel thwarts Hamas on the financial battlefield (Globes English | Israel Business Arena, 2023-11-19T19:05:30+00:00)
How does the method work?

"Money changers in places all over the world, let's say Turkey, receive money, and inform the hawaladars (money changers) in Gaza who transfer the money on
their behalf. When a customer comes to a hawaladar in Turkey and asks to transfer money to Gaza, he does not physically transfer money, but settles accounts
internally with money changers in Gaza, and Judea and Samaria. The funds are de facto not transferred. Occasionally, or when the amount of the debt reaches a
predetermined ceiling, a transfer is made between the money changers to reset the outstanding debt."

Is it possible detect the money pipeline between hawaladars and halt the transfer?

"Transfers are made between two ‘exchangers,’ and don’t include the identity of the beneficiaries, or the persons who gave the money. They don’t know what the
transactions were, they only know there are debts to offset. We are in a constant battle against this phenomenon.
</item 130>

<item 131>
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
</item 131>

<item 132>
Psagot worth 80% less since Rani Zim bought it (Globes English | Israel Business Arena, 2023-11-05T13:10:32+00:00)
It looks sexy and glittering from the outside, but you have to understand how this sector works."

Psagot’s business has been growing, but it is not managing to translate this into profits. Its mutual funds took in NIS 1.4 billion in October, and NIS 7
billion in the year to the end of October, which means that it has NIS 43 billion under management. Most of the incoming money, however, went into money market
funds, a product with negligible management fees and low profits.

Psagot posted a loss of NIS 27 million for the first half of 2023, which is largely attributed to its non-bank credit business, an activity begun before Zim
acquired the company. About six weeks ago, Psagot sold control of its main holding in this area, AppliCheck, to its founder, Meny Guy, and now holds 20% of that
company.

So what will happen now?
</item 132>

<item 133>
EU fires urgent warning at Elon Musk’s X over illegal content and disinformation following Hamas attacks (TechCrunch, 2023-10-10T23:47:38+00:00)
X should have “proportionate and effective mitigation measures” in place to tackle “the risks to public security and civic discourse stemming from
disinformation,” he also says.

Instead, the platform appears to be turning into an engine of disinformation — one that’s demonstrably enabled the very swift amplification of a smorgasbord of
toxic fakes around the Israel-Hamas war. Falsehoods that may be trying to manipulate opinion around the conflict, or otherwise exploit horrific events to drive
engagement (clickbait) or for even more bleak, cynical and potentially harmful ends.

“Public media and civil society organisations widely report instances of fake and manipulated images and facts circulating on your platform in the EU, such as
repurposed old images of unrelated armed conflicts or military footage that actually originated from video games. This appears to be manifestly false or
misleading information,” writes Breton. “I therefore invite you to urgently ensure that your systems are effective, and report on the crisis measures taken to
my team.”
</item 133>

<item 134>
Israel's prince of public diplomacy (Globes English | Israel Business Arena, 2023-12-03T12:50:26+00:00)
"We did not choose to release these prisoners who have blood on their hands. That's a disgusting accusation."

The strange question aroused anger and criticism worldwide but Kate Burley did not apologize and even justified her question on X (formerly Twitter) by saying
that interviewers sometimes present one side of an argument so that those being interviewed can refute it. She claimed that she was presenting a controversial
opinion that she had heard to allow the interviewee to respond.

Levy does not accept this explanation. "It's true that the role of the media is to challenge speakers with controversial opinions but it is also to filter out
the bullshit and to know when you have been told nonsense that requires no further comment," he says.

Levy posted the clip from the interview on his Twitter account and it received 16 million views and 15,000 shares (just from the Tweet). His number of followers
has soared from 24,000 before the war to 140,000 after the Sky News interview.
</item 134>

<item 135>
&#039;Massive intel failure by Mossad&#039;: Hamas&#039; surprise attack on Israel shocks internet (Business Today | Latest Stock Market And Economy News India,
2023-10-07T15:37:43+00:00)
"How come they never knew Hamas militants planned a sudden attack on Israel? Or was it a trap to get a reason to retaliate heavily? We wait to see how it goes
but it will be messy."

Mossad is overated how comes they never knew this Hamas militants and had planned a sudden attack on Israel? Or was it a trap to get a reason to retaliate
heavily?We wait to see how it goes but it will be messy. pic.twitter.com/W5vpoylus2 — Ben Muasya. (@muasya_ben) October 7, 2023

Another user said that no one can carry out such a major attack against Israel without intelligence support. "Who gave Hamas Intelligence? It was as if the
entire Israeli army and the Mossad were asleep."
</item 135>

<item 136>
How Chinese firm linked to repression of Uyghurs aids Israeli surveillance in West Bank (The Guardian, 2023-11-11T16:00:39+00:00)
“These technologies are deployed to restrict the freedom of movement of Palestinians,” Mahmoudi said. “In particular, your ability to move, to access work, to
access education, to access medical facilities is stifled based on the usage of AI-based surveillance like facial recognition.”

The Palestinian health ministry has said that more than 170 Palestinians have been killed in the West Bank in the past month. The intensity of the violence in
the West Bank has forced the displacement of at least 11 Palestinian communities, whose residents have historically refused to leave despite the difficulties
posed by both settlers and the Israeli Defence Forces.

“We see how the technology ends up being used to deter Palestinians in places like Silwan in East Jerusalem from resisting and dissenting the expanding illegal
settlements,” Mahmoudi said.

United Nations experts have warned that “the Palestinian people are at grave risk of genocide” as the Israeli army has bombarded Gaza, killing more than 10,000
Palestinians over the past month, according to the Gaza health ministry.
</item 136>

<item 137>
Israel thwarts Hamas on the financial battlefield (Globes English | Israel Business Arena, 2023-11-19T19:05:30+00:00)
Dozens of our staff have been called up to reserve duty, in large part managers working regularly in the fight against terror financing."

Since then, most of IMPA’s work has focused on identifying and blocking the terror money pipelines. "We work very reactively - we see a fundraising campaign,
try to deter it, and stop it from happening again. There are no breaks, because they are constantly active. It’s a daily struggle. Our analysts have been
sitting on the social networks from day two of the war, just manually monitoring visible sources of information on these networks to locate fundraising
campaigns for terrorist organizations operating in Gaza."

Three days after the war began, IMPA also issued a call to all global regulated entities for increased vigilance towards terrorism financing campaigns in
response to the ongoing war and state of emergency, and to report all activities that raise suspicion of terror support and terror financing, in an effective
and immediate manner.
</item 137>

<item 138>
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
</item 138>

<item 139>
Israel's blockade of Gaza means that a region the size of Philadelphia faces a real risk of starvation, says Peace Studies scholar (Fortune,
2023-10-13T19:50:48+00:00)
While Israel has granted permits to about 17,000 Gaza residents to enter and work in Israel, the food, fuel and medical supplies that people in Gaza use all
first pass through Israel.

Israel controls two physical checkpoints along Gaza, which monitor both the entry and exit of people and trucks. Israel limits the kind and quantity of
materials that pass into Gaza. And the blockades generally prohibit Gazans who do not have work permits or special clearance – for medical purposes, for example
– from entering Israel.

Israel’s restrictions through the blockade intensified since Hamas’ surprise attack on 20 Israeli towns and several military bases on Oct. 7, with Israel then
announcing a broad blockade of imports into Gaza. This stopped all food, fuel and medical supplies from entering the region.
</item 139>

<item 140>
EU fires urgent warning at Elon Musk’s X over illegal content and disinformation following Hamas attacks (TechCrunch, 2023-10-10T23:47:38+00:00)
A number of videos posted to X since the attacks have been identified as entirely unrelated to the conflict — including footage that was filmed last month in
Egypt and even a clip from a video game that had been posted to the platform with a (false) claim it showed Hamas missile attacks on Israel.

A Wired report yesterday summed up the chaotic situation playing out on Musk’s platform in an article entitled “The Israel-Hamas War Is Drowning X in
Disinformation.”

At one point, Musk himself even recommended people follow accounts that had posted antisemitic comments and false information in the past — although he
subsequently deleted the tweet where he had made the suggestion.
</item 140>

<item 141>
Palestine’s growing tech industry has been literally blown apart by Israel’s war on Hamas (TechCrunch, 2023-10-14T07:46:27+00:00)
Manara has around 100 software engineers in Gaza, some working remotely for tech companies in Silicon Valley/Europe.

Montauk said one software engineer who works at Upwork disappeared for several days, until being found alive.

Dalia Awad, whose Medium post about getting into Google from Gaza went viral in 2021 (it was at one point #1 on Hacker News and tweeted by Paul Graham),
returned to Gaza after her internships at Google and Datadog to graduate from university. She had a full-time job offer at Datadog in Paris but decided to stay
home in Gaza and look for a remote job so she could be close to family.

On Tuesday she wrote to Montauk, saying: “Tonight was the worst night ever. My family and I are good, thankfully. The bombing was everywhere and we couldn’t
know where it was because there was no internet. Many of my friends lost their houses in the Rimal area.
</item 141>

<item 142>
Office rents in Israel stay firm - for now (Globes English | Israel Business Arena, 2023-12-03T15:15:32+00:00)
They did not look in Tel Aviv where the prices are high, and two years ago contracts were closed for NIS 150 per square meter. We found that there are a huge
number of projects in the area between Rosh Laz and Kfar Saba. Millions of square meters are being built and I really don't know who will occupy all these
areas."

In his opinion, there is an advantage to offices in a good location, like Park Naimi in the central region (Messubim Junction) near Roads 4 and 1. "It sits in a
good location." But Amosi is bothered by offices built without an anchor tenant to begin with. "Without a tenant for which the building is being specifically
constructed for marketing. Even in Petah Tikva they are building half a million square meters of new office space."

There was Covid and then there was a crisis in high-tech that led to a chain reaction of reduced spending. Companies began to check every investment.
</item 142>

<item 143>
Dissecting impact of Israel-Hamas conflict on markets  (Business Line, 2023-10-14T15:20:36+00:00)
A massive strike by Israel in Gaza, potentially killing civilians in collateral damage, may attract more of the Middle East countries, including the de-facto
leader Saudi Arabia to raise serious issues against Israel on humanitarian grounds. It will surely slow down the deal between Saudi and Israel that the US was
facilitating. Besides Gaza, clashes have already been ongoing along Israel’s borders with Syria and Lebanon. If Iran gets dragged into the conflict, on account
of claims of funding Hamas, this could embroil the entire Middle East in crisis.

In this scenario, we see a major upward pressure on world inflation, on account of disruption in crude oil and world trade logistics.

Possible disruption in crude and trade logistics

Even before the Hamas attack, Saudi Arabia and Russia further cut oil production, in an already tight supply market. Iran is a big incremental supplier of oil,
contributing 3 per cent to the global supply and any escalation risks taking energy prices higher. For security reasons, Israel has already told Chevron to shut
down its offshore energy platform.
</item 143>

<item 144>
Israel’s startup ecosystem: down but not out (TechCrunch, 2023-10-13T19:10:07+00:00)
“This has inevitably strained many businesses,” he said.

Lazer Cohen, whose company Concrete Media works with many startups, says people are contributing however they can, but the businesses need to keep running, too.

“Looking at our clients and my agency, 10-25% of Israeli team members have been called up to reserve duty,” he said. Others on the team are helping by donating
blood, hosting survivors of the attacks, packing supplies for soldiers or covering for a team member who was called up.

The economy matters, too

While everyone is concerned about the war and its fallout, startup founders and their investors also recognize the importance of keeping these businesses going.
For most Israeli startups, the customer base is global and for many, their go-to-market teams are in the U.S. and hence not directly affected by the war. The
current situation may slow down product development but won’t directly affect sales in the short run.

While customers have been understanding for the most part, Cohen says that companies are working to continue operating under difficult conditions.
</item 144>

<item 145>
Israel's defense undone by reliance on technology (Globes English | Israel Business Arena, 2023-11-05T13:35:33+00:00)
Technology greatly influences our way of thinking and is seen as the answer to everything - only no one ever asks themselves what the vulnerabilities are, and
what is the backup plan for the doomsday scenario when the technology layer collapses."

Barnea compares Israel’s sense of technological superiority with US activity during the Vietnam War between 1965 and 1968. "The Americans relied on massive
aerial bombardment with precision bombs and napalm bombs that burned huge areas, and advocated the "scorched earth" concept. They convinced themselves that the
Vietcong could not withstand it. In practice, the North Vietnamese army studied the American activity. It dug tunnels, moved equipment and people between
bombings, eventually enabling it to reach the important bases in the south of the country, and overwhelm the Americans. In fact, the US military so believed in
the damage it was causing that they reported a far greater number of casualties on the other side than the actual number, which in turn created an illusion of
victory.
</item 145>

<item 146>
Israel thwarts Hamas on the financial battlefield (Globes English | Israel Business Arena, 2023-11-19T19:05:30+00:00)
"The most significant way to finance terrorism is to finance countries, not fundraising campaigns. These have intensified greatly over the last month, but the
core of the budget - for Hamas, Hezbollah, the Houthis, and the Palestinian Islamic Jihad is Iran, in particular the Quds Force (the special forces of the IRGC,
Iran's Islamic Revolutionary Guard Corps). Hamas has all kinds of additional sources of self-financing, including businesses, associations, investments, and all
kinds of arrangements they’ve tried to set up over the years. They need state funding, and without Iran they have no ability to exist."

How much money does Iran transfer to Hamas?

"As far as we know, the budget from Iran to Gaza is in the order of $100 million a year. Gaza could do very nice things with this money, make it even more
beautiful than Dubai. But from what we know, most of this budget goes to the military wing of Hamas."

Qatar also transfers money to Hamas.

"Qatar transferred suitcases of cash to Gaza through Israel.
</item 146>

<item 147>
Israel's prince of public diplomacy (Globes English | Israel Business Arena, 2023-12-03T12:50:26+00:00)
One of the most significant occasions on which Levy was defending Israel was in 2013, when he was an undergraduate at the University of Oxford, and was
conducting a debate with British MP George Galloway on his remarks about Israel. "Galloway is known as a notorious Israel hater. He arrived an hour late gave
his crazy speech and sat down and then I spoke. In the middle of the speech I said 'we' referring to the State of Israel, and he stood up and asked me 'what do
you mean we? Are you Israeli? When I answered yes, he said 'I don't do debates with Israelis. Goodbye' and left. It was filmed and the next morning all the UK
media reported on it. It even made it into a cartoon in "The Times."

That was a moment that reverberates for Levy when he sees what is currently happening in universities around the world.
</item 147>

<item 148>
Meta says it’s prioritizing livestreaming checks during Israel-Hamas war (TechCrunch, 2023-10-13T12:43:45+00:00)
Meta also says it’s prioritizing checks on livestreaming functions on Facebook and Instagram — including watching for any attempts by Hamas to use the tools to
broadcast footage of captured Israelis or other hostages.

In a particularly disturbing report on Israeli media this week, which was widely recirculated on social media, a girl recounted how she and her family had
learnt about the death of her grandmother after Hamas militants had uploaded a video of her dead body to Facebook, apparently using her own mobile phone to post
the graphic content to the dead woman’s Facebook page.

“We recognize that the immediacy of Live brings unique challenges, so we have restrictions in place on the use of Live for people who have previously violated
certain policies. We’re prioritizing livestream reports related to this crisis, above and beyond our existing prioritization of Live videos,” Meta wrote,
highlighting measure it took in the wake of the 2019 Christchurch attacks in New Zealand when a single shooter livestreamed a killing spree that targeted two
mosques on Facebook.
</item 148>

<item 149>
Office rents in Israel stay firm - for now (Globes English | Israel Business Arena, 2023-12-03T15:15:32+00:00)
But we all understood that we have one home and must keep it as the best possible place. I see there has been a movement of people interested in renting offices
in the last two and a half weeks and the market is alive and kicking. There are many meetings and tours of the area. At the moment we are seeing companies
searching for 10,000 or 15,000 square meters."

Newmark Natam VP real estate services Or Ben Zvi Klein explains that there are even companies interested in the southern region and there is a market for deals
and factories in the region. He says, "We managed to do such deals, such as lawyers, small high-tech companies, call centers, warehouses moving from Ofakim and
Sderot towards Beer Sheva and Kiryat Gat on short contracts, so as soon as the area is restored they will return."

Ben Zvi Klein says "In the north, I am marketing a building in Nof Hagalil. All the areas in Metula, Kiryat Shmona, etc.
</item 149>

<item 150>
Israel thwarts Hamas on the financial battlefield (Globes English | Israel Business Arena, 2023-11-19T19:05:30+00:00)
We are in a constant battle against this phenomenon. In recent years, Israeli authorities have designated several currency service providers in Gaza as conduits
facilitating the transfer tens of millions of dollars a year to terrorist organizations in Gaza."

Another way to transfer money is trade. Transferring goods, or inflating their value. For example, only days ago, containers of goods worth hundreds of
thousands of shekels were seized at Ashdod Port, which were destined for Hamas merchants in Nablus and other cities, with the proceeds intended to go on to
finance Hamas operations. Another example is the 23 tons of chocolate bars that were seized in August 2021 in a joint operation by the NBCTF, AMAN, and the Tax
Authority at the Nitzana Border Crossing between Israel and Egypt. It was suspected that the snack bars, destined for Gaza, were purchased with terror financing
funds, with the proceeds from their sales earmarked for Hamas.

Another affair that was uncovered, combined trade and hawala.
</item 150>

<item 151>
Israel's defense undone by reliance on technology (Globes English | Israel Business Arena, 2023-11-05T13:35:33+00:00)
They told themselves, we have B-52 bombers, there's no way we can't win."

Technological sophistication and the massive investment in intelligence means have greatly increased the IDF's visual intelligence gathering capabilities,
according to former IDF Intelligence Directorate head General (ret.) Aharon Ze'evi-Farkash. "I'm sure it doesn't come at the expense of human sources, but as
time goes by, gathering visual intelligence is easier than human sources and they bring better results. It's hard to bring in a Palestinian 'Ashraf Marwan,' the
agent who passed the information to Israel before the Egyptian attack in 1973. It’s a problem because the human source is essential to provide an interpretation
of the rest of the information that’s received, and to make decisions. Golda knew who Marwan was and expected to hear what he would say about the Egyptian
deployment in the south." At the same time, according to "The New York Times" a year before the attack, the IDF stopped monitoring Hamas' radio communications
last year.
</item 151>

<item 152>
Israel's prince of public diplomacy (Globes English | Israel Business Arena, 2023-12-03T12:50:26+00:00)
Levy describes these moments as intensely frustrating. He recounts, "In a BBC interview, the interviewer told me 'Hamas denies what you are saying,' and you see
the frustration on my face when I tell her that of course Hamas denies this. Hamas denies that it is even holding hostages. Hamas massacres, beheads, rapes,
burns families, and then, day and night, denies that it did this.

"Some journalists around world see that Hamas continues to lie about the biggest things when the whole truth is in front of everyone's eyes, and they continue
to echo the lies. This is not only a kinetic war in Gaza, it is also an information war."

Two months now, Levy has been fighting in this arena with the tools at his disposal. "We are fighting to make it clear to the world that the information coming
out of Gaza comes either directly from Hamas or from independent reporters and photographers that are part of the system in Gaza.
</item 152>

<item 153>
Israel's defense undone by reliance on technology (Globes English | Israel Business Arena, 2023-11-05T13:35:33+00:00)
The US had put stock in Israeli intelligence regarding Hamas in recent years and hadn’t monitored it independently.

The human factor

The technological concept is, of course, not limited to the border fence, or to intelligence, and is not just a product of Operation Protective Edge. For years,
the IDF has been praising the ethos of a small and smart army, implicitly if not explicitly. In recent years, it has publicized countless technological projects
and present itself as a high-tech army: establishing a technological division, called Shiloh, to coordinate the development of technologies for all branches of
the army, and with the Directorate of Defense Research & Development (IMOD DDR&D or MAFAT).
</item 153>

<item 154>
India to be one of world's fastest growing economies over next decade (Zee Business, 2023-10-14T12:17:33+00:00)
Emerging market economies with large volumes of USD denominated debt are especially vulnerable as they could be caught in a vicious circle of their external
debt (in local currency terms) ballooning due to strong DXY and their servicing ability being impaired by tepid economic activity owing to high rates. Even
advanced economies have felt the heat, and the ECB etc. have maintained a hawkish narrative, Jain said.

Another developing story seems to be the greenshoots of recovery in China backed by domestic consumption in the Golden week, and tourism related to the Asian
Games. For now, these seem to buttressed on stimulus and base effects as China is now fully open.

The long-term trajectory remains to be seen. In any case, for now this has provided a floor for commodity prices, especially base metals. Fickle commodity
prices will also be victims of fresh geopolitical tensions in West Asia, which has pushed up Brent crude. Food prices could also play truant with climate change
affecting cropping area worldwide: sugar and rice prices are booming, the note said.
</item 154>

<item 155>
Israel's prince of public diplomacy (Globes English | Israel Business Arena, 2023-12-03T12:50:26+00:00)
It was the scariest experience in my life. I remember a child who looked out the window and said, 'Dad, I think I saw a missile.'"

When I actually immigrated to Israel, the taxi driver told me that the war had finished six months previously. Even so I reported the next day to the IDF
Induction Center in Tel Hashomer."

Levy served in the command center of the IDF coordinator of activities in the administered territories, which is responsible for civil policies and security
coordination with the Israeli government in Judea, Samaria and the Gaza Strip. After his army service he worked as a newsreader for the English news on the
Israel Broadcasting Authority and then as a newsreader for i24News. He served as foreign media advisor for President Isaac Herzog for two years until May 2023
and has translated some 30 books from Hebrew to English. He was also active in the protests against the government's judicial reform.
</item 155>

<item 156>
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
</item 156>

<item 157>
Israel's defense undone by reliance on technology (Globes English | Israel Business Arena, 2023-11-05T13:35:33+00:00)
In an article five years ago, Ortal, currently in active military service an unavailable for interview, wrote, "Israeli restraint as regards proactive thwarting
of offensive capabilities in the Gaza Strip stems from a clear Israeli strategy that strives to reduce the influence of the enemy on the current routine of life
in Israel, even at the price of worsening of the threat in the future." Ortal pointed out that this policy was natural and that "a Western nation cannot lead
its life in an endless state of emergency. But alongside the understanding of the need for a containment policy, it must be recognized that the risks are high,
as evidenced by the steeply worsening intensity of conflicts between Israel and the terrorist organizations in Gaza."

According to Ortal, in recent decades, Hamas and Hezbollah developed ballistic missiles and terror tunnels in response to Israeli policy that sought minimal
friction with the enemy through separation and withdrawal from the security zone in southern Lebanon, and the Gaza Strip.
</item 157>

<item 158>
Israel's defense undone by reliance on technology (Globes English | Israel Business Arena, 2023-11-05T13:35:33+00:00)
Ortal points out that between Operation Pillar of Defense in 2012 and Operation Protective Edge in 2014, Israel significantly reduced targeted countermeasures
against terrorist operatives, and none focused on Hamas operatives. According to his analysis, this was because, prior to the Iron Dome coming into use in 2011,
the most dangerous threat posed by Gaza developed in the period preceding Operation Protective Edge. The understandings that Israel reached with Hamas in 2012
were made "to stop the fighting", Ortal says, and to get life back to normal as quickly as possible. This, after air raid sirens sounded in Tel Aviv and
Jerusalem for the first time since the Yom Kippur War, and the education system shut down for more than a week.

Even after Iron Dome, Israel found it difficult to stand up against the significant disruption of daily life on the home front.
</item 158>

<item 159>
"There are no sacred numbers" (Globes English | Israel Business Arena, 2023-10-12T18:50:29+00:00)
I’m also sure that there are various budget items that were approved that don’t support economic growth, and that don’t need to be implemented in the new
reality. Such a policy will be accepted with complete understanding by investors overseas and in Israel, and also by the credit rating agencies."

What else do you propose on the economic policy plane?

"Despite the uncertainty over how the war will develop, alongside an emergency budget, this is the time to start preparing a general economic plan with a
strategy for rehabilitating the economy after the war. It’s important to start planning professionally and in detail all aspects of rehabilitating the
settlements that have been damaged or destroyed in the south, rehabilitation of infrastructure, the health system, and the civilian systems that need
attention."

How do you propose doing this?

"One possibility is to task the Bank of Israel and the Ministry of Finance Budgets Division with coordinating the work, with help from the various research
institutes and economists, engineers, and professionals in academic institutions and in the private sector.
</item 159>

<item 160>
Israel's prince of public diplomacy (Globes English | Israel Business Arena, 2023-12-03T12:50:26+00:00)
This is what gives us legitimacy in this war against Hamas and the understanding that it not possible not to respond to this."

Why is it so hard for the world to understand this point of view?

"We are faced with difficult images coming out of Gaza. Israeli TV does not show what viewers abroad see of the destruction as a result of the military campaign
to destroy the terrorist infrastructure built beneath houses, hospitals, mosques and schools. The world sees these pictures and wants to understand why we are
doing this to civilians in Gaza. We are asked for how long? What's the limit? And we have to explain things that to Israelis sound self-evident, but in the
world to those who do not live in our reality, they are incomprehensible. We must explain that this is a war imposed by Hamas through the most terrible massacre
since the Holocaust, and it is a war that we must win because Hamas has repeated that it wants to carry out more October 7s until it murders every man, woman
and child in our country."

Do the explanations produce greater acceptance?
</item 160>

<item 161>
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
</item 161>

<item 162>
Israel’s startup ecosystem: down but not out (TechCrunch, 2023-10-13T19:10:07+00:00)
Making sure everyone is OK

The founders and operators that we spoke to stressed after they ensured the safety of their teams, they have gingerly started to approach how to resume work.
It’s not a simple formula.

“Currently, the emphasis is on finding a balance between supporting Israeli team members, some of whom want to keep working to clear their minds a little from
what’s happening, and some who cannot even think of working,” Omer Davidi, CEO & co-founder, BeeHero, an Israeli agritech startup, told TechCrunch. “The
priority is to focus on core company operations, especially in the short term, as we await a clearer understanding of the unfolding situation,” Davidi said.

Yonatan Cohen, co-founder and CTO of Quantum Machines, says that the war is clearly affecting people, but they are returning to work. “I can’t deny that we all
had trouble concentrating on work during the first few days of the war, ” he said.
</item 162>

<item 163>
India to be one of world's fastest growing economies over next decade (Zee Business, 2023-10-14T12:17:33+00:00)
India's strong FDI inflows have been boosted by large inflows of investments from global technology MNCs such as Google and Facebook that are attracted to
India's large, fast-growing domestic consumer market, as well as a strong upturn in foreign direct investment inflows from manufacturing firms.

Overall, India is expected to continue to be one of the world's fastest growing economies over the next decade. This will make India one of the most important
long-term growth markets for multinationals in a wide range of industries, including manufacturing industries such as autos, electronics and chemicals to
services industries such as banking, insurance, asset management, health care and information technology, it added.

Brahma Chellaney, professor of strategic studies at the New Delhi-based Center for Policy Research, wrote in a recent article that as India's geopolitical,
economic and cultural clout grows, so does its global footprint.
</item 163>

<item 164>
Palestine’s growing tech industry has been literally blown apart by Israel’s war on Hamas (TechCrunch, 2023-10-14T07:46:27+00:00)
Entire middle-class neighborhoods are being destroyed.”

She said in the past if an entire neighborhood got destroyed, it was usually one bordering Israel and a poorer area, thus less impacting the tech sector.

“The tech sector is almost completely unable to function in Gaza right now,” she said. “Most people are in too much danger to be able to work; some have
evacuated three times in the past 24 hours, moving from friend’s house to family house, because each neighborhood they end up in is the next one being bombed.
They usually receive warnings to evacuate their homes 10 minutes before a bombing, so they don’t sleep and monitor the situation constantly ready to evacuate in
a minute’s notice.

“Most people have lost cell phone connections and internet access completely, or have some access to 2G only on their cell phones. Electricity is no longer
being provided even for a few hours a day now, and people are running out of gas for their generators,” she added.
</item 164>

<item 165>
Israel’s startup ecosystem: down but not out (TechCrunch, 2023-10-13T19:10:07+00:00)
Other countries and regions have reported similar declines in their private-market capital flows this year.

As the war enters its sixth day, many people are being called up to the reserves, or volunteering to help in other ways. With the tech industry skewing younger,
it’s estimated that anywhere between 10% and 30% of all of Israel’s tech employees are getting mobilized. More than 500 VCs have pledged their support of the
efforts, too.

“In the spirit of peace and unity, we encourage the global venture community to support and engage with Israeli startups, entrepreneurs, and investors as they
navigate through these challenging times,” the signatories wrote.

To better understand the on-the-ground situation for Israeli entrepreneurs, we spoke to a number of startup founders, PR people who work with startups and
investors. The predominant response was that the businesses have to continue to operate as best they can, to help ensure the economic viability of the country.
</item 165>

<item 166>
ASX set to rise ahead of inflation report after big tech lifts Wall Street (The Sydney Morning Herald, 2023-10-24T20:05:06+00:00)
Google, which is also seeking to capitalise on surging demand for AI technology, saw revenue climb 11 per cent to $US76.7 billion, with net income of $US19.7
billion thanks to a recovery in digital advertising revenue. However, its closely watched cloud division, which houses its data storage business and many of its
AI efforts, missed Wall Street expectations. “Investors were disappointed by the relatively weak performance at its Google cloud platform, which is at risk of
falling further behind” competitors’ offerings, Jesse Cohen, a senior analyst at Investing.com, wrote in an email. Loading During trading hours, the S&P 500
slipped off session highs, led by losses in energy shares as oil slid below $US84 a barrel, but once again the index found support above the key 4200 mark.
Verizon Communications, 3M and General Electric climbed on bullish forecasts. Facebook and Instagram owner Meta dropped after being sued by California and dozen
of other US states over harmful youth marketing claims.
</item 166>

<item 167>
Israel thwarts Hamas on the financial battlefield (Globes English | Israel Business Arena, 2023-11-19T19:05:30+00:00)
Most of the money comes from oil, but there’s actually an Iranian security system budget dedicated to this."

Another problem to be dealt with is the addiction to the cash received from the terrorist organizations. "Because it involves cash in such huge amounts, a
situation has arisen in which the populations in Gaza and Lebanon become addicted to financing from Iran. There is internal collapse and a complete disruption
of the ability to receive funds another way. This makes terrorism a very profitable business. It destroys the civic structure, unemployment rates rise very
high, and being a Hamas operator becomes profitable. It's a vicious circle that feeds on itself. This is an alternative banking system disconnected from the
general system. The Iranians are building whole mechanisms to enable intake of this money. This is something bigger than deterring one transfer or another."

Can the current global mobilization alter the fight against terror financing?

"Discussions with countries around the world and immediate deterrence are not long-term solutions.
</item 167>

<item 168>
People are turning to Snap Map for firsthand perspectives from Gaza (TechCrunch, 2023-11-03T17:24:18+00:00)
“Snap Maps is a WEALTH of real-time information and is an important source for all journalists who aren’t on the ground right now,” X user inejmydarling posted.

Snap didn’t provide TechCrunch with hard data, but confirmed to TechCrunch that since October 7, the company has seen a “moderate” increase in submissions to
public Stories from Gaza. The company also said that more people from around the world are viewing content from the region. In the weeks since Israel’s blockade
of the territory began, screen recordings of the map, which displays bright red hotspots throughout northern Gaza, have been shared online.

In recent videos posted from Gaza City on Thursday night, for example, users recorded bombings from their windows. Videos posted from the previous morning
showed smoke rising from remaining buildings, demolished neighborhoods and people crowding around medical vehicles for treatment.

I’m begging you guys to please PLEASE check snap maps. Look at the difference between the living conditions just a few miles away.
</item 168>

<item 169>
"There are no sacred numbers" (Globes English | Israel Business Arena, 2023-10-12T18:50:29+00:00)
Alongside this, tourism, commerce, transport services, entertainment, and restaurants will be hurt. As in the Covid pandemic, the self-employed and small and
medium-size businesses may be hurt, particularly those that operate with high leverage."

On Monday, the Bank of Israel announced a dramatic plan to sell $30 billion of its foreign currency reserves to stabilize the shekel. The shekel has in fact
recovered slightly, and is traded at around NIS 3.96/$.

What’s your view of the Bank of Israel’s move in the foreign exchange market?

Leiderman: "It’s important to welcome the Bank of Israel’s decision to intervene, as necessary, in the foreign exchange market, in order to ensure the market’s
regular operation. The decision to extend the term of Amir Yaron as governor of the bank at least for the duration of the war, and I hope beyond that, is also a
stabilizing factor. The banking system is stable, and there is enough liquidity in the system.
</item 169>

<item 170>
Meta says it’s prioritizing livestreaming checks during Israel-Hamas war (TechCrunch, 2023-10-13T12:43:45+00:00)
“In the three days following October 7, we removed or marked as disturbing more than 795,000 pieces of content for violating these policies in Hebrew and
Arabic,” it wrote. “As compared to the two months prior, in the three days following October 7, we have removed seven times as many pieces of content on a daily
basis for violating our Dangerous Organizations and Individuals policy in Hebrew and Arabic alone.”

In light of the dialled up attention on and concern about the situation, Meta says it’s possible non-violating content may be removed “in error”.

“To mitigate this, for some violations we are temporarily removing content without strikes, meaning these content removals won’t cause accounts to be disabled,”
it notes. “We also continue to provide tools for users to appeal our decisions if they think we made a mistake.”

Compliance with the bloc’s Digital Services Act (DSA) kicked in for Meta in August as the owner of a so-called very large online platform (VLOP).
</item 170>

<item 171>
How Chinese firm linked to repression of Uyghurs aids Israeli surveillance in West Bank (The Guardian, 2023-11-11T16:00:39+00:00)
“Hikvision has never knowingly or intentionally committed human rights abuses itself or acted in willful disregard and will never do so in the future,” the
company’s statement reads.

Experts on surveillance tools used in the repression of Uyghurs argued the company’s history shows Hikvision has not followed through on previous commitments to
preserve human rights.

“Hikvision’s critical role in surveilling and oppressing Muslims in Xinjiang and the company’s failure to take accountability shows that the company is not
serious about ethics or protecting human rights,” said Conor Healy, the director of government research at surveillance research publication Internet Protocol
Video Market (IPVM) in a statement to the Guardian.

The Hikvision headquarters in Hangzhou, in eastern China’s Zhejiang province. Photograph: AFP/Getty Images

The report identified specific products deployed in the West Bank that come enabled with human and vehicle recognition features out-of-the-box.
</item 171>

<item 172>
Israel thwarts Hamas on the financial battlefield (Globes English | Israel Business Arena, 2023-11-19T19:05:30+00:00)
This is a real-time deterrence," reveals IMPA director general Adv. Ilit Ostrovitch-Levi. "And then there was a domino effect. Following this blocking, more
countries began to look around, and blocked funds intended for terror. All this information, which is now shared at an international level, leads to the closing
of more and more Hamas funding pipelines, in real time. With worldwide cooperation, Israel’s security and enforcement authorities are thwarting the transfer of
millions of dollars earmarked for terrorism, every day."

Headed by Ostrovitch-Levi since May 2022, IMPA is an intelligence body that conducts the most complex of international economic investigations, and fights
terror financing routinely. On October 7, Ostrovitch-Levi received a painful reminder of the vital importance of her work. "Already on that Saturday night, with
Israeli under heavy rocket fire, we talked about preparing ourselves for the campaign we’re now entering, the fight against terror financing channels.
</item 172>

<item 173>
Israel thwarts Hamas on the financial battlefield (Globes English | Israel Business Arena, 2023-11-19T19:05:30+00:00)
With them and with the US, we established a kind of task force, which is not subject to any country or unifying body, countries that are working in
coordination, and meet every few days to exchange intelligence, and advance the struggle."

In general, following an appeal by IMPA to its counterparts around the world, there has been a dramatic increase in intelligence coming to Israel from abroad.
"The amount of information doubled in the month of fighting, compared with the monthly average. Before the war, we received about 24 intelligence reports a
month from parallel authorities, compared with 50 today."

Countries around the world cooperating with Israel to fight terrorism sounds almost ideal, but it’s hard not to wonder where they were before.

"Many countries felt this had nothing to do with them, that it wasn’t their struggle.
</item 173>

<item 174>
Israel's defense undone by reliance on technology (Globes English | Israel Business Arena, 2023-11-05T13:35:33+00:00)
Iron Dome was so successful it not only supported the decision-making process but fundamentally changed it. Up until October 7, it served as a very successful
plaster to threats to a sovereign state, because what legitimacy would a state leader have for going to war when no citizens were harmed?"

Brigadier General Eran Ortal, until recently the commander of The Dado Center for Interdisciplinary Military Studies, a military research center subordinate to
the Operations Directorate, also believes that various technological measures such as the Iron Dome, and the barrier, influenced decision-making in Israel. In
his estimation, these helped the political echelon conduct a policy of military restraint towards the Gaza Strip, which in turn allowed Hamas to strengthen and
gain offensive capabilities.
</item 174>

<item 175>
Sources: Palo Alto in advanced talks to buy Talon and Dig in a $1B security sweep (TechCrunch, 2023-09-26T22:43:47+00:00)
Palo Alto Networks’ stock price has been on the rise on the back of strong earnings and growing demand for cybersecurity services, and now the company is using
that momentum to do a little shopping.

TechCrunch has confirmed with multiple sources that Palo Alto is in advanced negotiations to buy not one, but two, security startups out of Israel for around $1
billion altogether to expand its portfolio of services.

Specifically, it is looking at Talon Cyber Security — which has developed an enterprise browser aimed at security distributed workforces — for between $600
million and $700 million; and Dig Security — a specialist in securing data across public clouds — for between $300 million and $400 million. Palo Alto is
publicly traded and currently has a market cap of close to $70 billion.

Both startups are less than three years old, and in both cases these would be strong outcomes compared to their existing valuations.

Talon has raised around $143 million, and Dig has raised only around $45 million.
</item 175>

<item 176>
Israel’s startup ecosystem: down but not out (TechCrunch, 2023-10-13T19:10:07+00:00)
Mike Butcher, Frederic Lardinois, Anna Heim and Kyle Wiggers also contributed to this report.
</item 176>

<item 177>
Israel's defense undone by reliance on technology (Globes English | Israel Business Arena, 2023-11-05T13:35:33+00:00)
Israel's security concept was updated by Dan Meridor and Lt. Col. Ron Eldadi, with the addition of a fourth component, defense, to the three components of
Israel’s traditional national security doctrine as determined by Ben-Gurion: deterrence, warning, and decisive victory, leading to the development of systems
such as the Iron Dome, and David's Sling (formerly called Magic Wand)."

But, emphasizes Matania, "The IDF senior officers aren’t technologically savvy as a whole, some see these systems as black boxes, and don't always understand
their advantages and disadvantages. At the West Point or Annapolis military academies, it's customary to teach technological subjects as well, because they
understand that the military profession today requires a basic understanding of the field. The correct way to integrate technology with security is to implement
it as part of an operational concept, not as a single component, and to assume that it is not perfect, but has vulnerabilities, and may suffer from system
failures.
</item 177>

<item 178>
Psagot worth 80% less since Rani Zim bought it (Globes English | Israel Business Arena, 2023-11-05T13:10:32+00:00)
In late August 2021, Rani Zim completed one of the more surprising moves in his meteoric business career when he bought Psagot Investment House for NIS 405
million from Altshuler Shaham.

Before that acquisition, Zim had made his fortune in food retailing, setting up, together with his brother Adi, the Kimat Hinam supermarket chain, which was
sold in an impressive exit, and in income producing real estate, with the commercial centers company that bears his name.

But just over two years since the deal that was meant to move him up a league, Group Psagot for Finance and Investments (TASE: GPST), which holds the investment
house that was once the biggest in Israel, has a market cap of just NIS 97 million, after a 75% decline in its share price in the past year, and an 80% since
the acquisition.
</item 178>

<item 179>
Office rents in Israel stay firm - for now (Globes English | Israel Business Arena, 2023-12-03T15:15:32+00:00)
However the company added that due to the uncertainty about the length of the war and its development, it could not assess the future impact of the war on
business activities in Israel in general and on the company in particular.

Amot Investments (TASE: AMOT), another of the biggest companies in the income-producing property sector, has 1.15 million square meters of office space for
leasing with 93.5% occupancy with a further six projects in various stages of construction. Amot wrote, "In the third quarter several new contracts were signed
including the exercising of options and the renewal of immaterial contracts for 14,000 square meters of space for an unchanged rent."

Amot raises concerns about the continuation of the war which would lead to damage to the economy, including to the company's tenants. The report says, "The
uncertainty that existed in the profitable real estate market in Israel even before the outbreak of the war and that was felt in the moderation in demand and
the lengthening of the negotiations to close agreements, has intensified following the war.
</item 179>

<item 180>
Israel's defense undone by reliance on technology (Globes English | Israel Business Arena, 2023-11-05T13:35:33+00:00)
The upper section of the barrier was based mainly on a fence called the "sand clock," which had only proved itself in stopping illegal immigrants on the
Israel-Egypt border - the same fence that then-US President Donald Trump enthused over, and wanted to duplicate on the US southern border.

The cost of the barriers was NIS 3.5 billion, mostly for the below-ground section. It was presented as a high-tech project and as a great technological
achievement that would be an additional layer of protection from the Gazan threat, along with the Iron Dome. The Ministry of Defense (MOD) boasted that "the
amount of concrete invested in it could pave a road from Israel to Bulgaria, and the amount of iron and steel could equal an iron bar from here to Australia".
</item 180>

<item 181>
'Too big to fail' Egypt faces economic crisis but has an anti-Gaza refugee policy. Israel and the U.S. hope that will change (Fortune,
2023-10-22T15:15:47+00:00)
There was evidence of that international focus on Saturday when El-Sisi hosted what’s billed as a “Summit for Peace” in Cairo, with Middle East and European
leaders in attendance.

Diplomatic Onslaught

The recent flurry of diplomacy centered on Cairo has marked something of a return to Egypt’s traditional role figuring prominently in every discussion over
power politics across the region in the latter half of the 20th century.

It rallied Arab forces and led the 1973 attack on Israel that triggered the Yom Kippur war, before the two countries signed a peace treaty and established full
diplomatic relations in 1980, going on to become strategic allies.

In the days since Hamas, which the US and Europe designate a terrorist group, launched its attack on Israel, El-Sisi has been courted by a succession of world
leaders. US President Joe Biden reaffirmed the two countries’ “enduring, strategic partnership” in a call.
</item 181>

<item 182>
Office rents in Israel stay firm - for now (Globes English | Israel Business Arena, 2023-12-03T15:15:32+00:00)
We have such inquiries in Haifa, Tel Aviv and Rehovot. There is some revival in the market, but property owners have not cut rents."

Companies subletting are under pressure

So if there is huge supply and a fall in demand for offices, why aren't rents falling?

Amosi says, "The prices have fallen by about 10% at most. Those cutting rents are those who bought buildings in purchase groups like BSR City where many
individuals bought as a profitable investment. The construction of the building is finished and suddenly the payments such as management fees, mortgage and
property taxes drop. In such cases there are people who are thinking of selling, and in these places we may see a drop in prices."

Ben Zvi Klein says that prices won't go down because people have learned lessons from the past. He says, "Everyone was burned by Covid.
</item 182>

<item 183>
Israel's defense undone by reliance on technology (Globes English | Israel Business Arena, 2023-11-05T13:35:33+00:00)
Thirdly, as long as the rockets are intercepted in the skies over Israel, and not the skies over Gaza, the Israeli home front is forced to experience sirens,
security rooms and shelters, and disrupted routine living. In other words, even the complete success of the Iron Dome left daily life on the home front in the
hands of the terrorist organizations."

In 2018, Ortal wrote about "the barrier" that, "it would be wrong to assume it will turn out to be more immune than its predecessors. The longer as we delay
cutting the direct connection between the Hamas rockets and those of our other enemies, who make extensive use of this method of operation, and the idea of
attacking our territory, the longer we will be condemned to watch from the sidelines and look at their constant enhancement."

A strategic surprise

In the months leading up to October 7, the former head of the Planning Division, Major General (Res.)
</item 183>

<item 184>
Meta has a moderation bias problem, not just a ‘bug,’ that’s suppressing Palestinian voices (TechCrunch, 2023-10-19T23:43:15+00:00)
During the last violent outbreak between Hamas and Israel in 2021, a report commissioned by Meta and conducted by a third party concluded that the company’s
actions had an “adverse human rights impact” on Palestinian users’ right to freedom of expression and political participation.

Meta communications director Andy Stone declined to comment on the record, and pointed TechCrunch to Meta’s newsroom post about the conflict, which was updated
on Oct. 18 with a statement addressing the shadowbanning claims.

“Our policies are designed to keep people safe on our apps while giving everyone a voice,” the post stated. “We apply these policies equally around the world
and there is no truth to the suggestion that we are deliberately suppressing voice … We can make errors and that is why there is an appeals process for people
to tell us when they think we have made the wrong decision, so we can look into it.”

The belief that Meta shadowbans, or limits the visibility of, content about Palestine is not new.
</item 184>

<item 185>
Office rents in Israel stay firm - for now (Globes English | Israel Business Arena, 2023-12-03T15:15:32+00:00)
"The company's management estimates that given that the war will focus only on the southern front and the duration of the fighting at the current intensity will
not exceed two to three months, then the effect of the war is not material on the company's business. In the aforementioned situation, the company's management
estimates that despite the damage to its revenue, which cannot yet be accurately estimated, they will be reflected in the company's annual NOI and FFO within
the forecast. "In the company's assessment, the continuation of the fighting for a long time and/or a full conflict on the northern border front (or on other
fronts) will result in a significant and wider damage to the economy, including deepening the damage to private consumption and businesses, including the
company's tenants, and as a result will cause a decrease in payments and changes in other economic parameters."

The supply: Millions of square meters between Kfar Saba and Rishon Lezion

Even before the war, the industry was talking about there being too large a supply of office space.
</item 185>

<item 186>
Israel thwarts Hamas on the financial battlefield (Globes English | Israel Business Arena, 2023-11-19T19:05:30+00:00)
We don't always know the results."

"Gaza could be more beautiful than Dubai "

The network to block terror financing funds includes many entities, including private citizens. "The world's financial intelligence authorities are now at the
heart of this struggle, and we’re working together to thwart the financing channels that we’ve located. In addition, we’ve been approached by many experts from
the private sector; people with intelligence experience because they’ve worked in these organizations, or have high-tech experience, and have mobilized like
crazy. Israeli entrepreneurs in Silicon Valley have contacted us; they write code, search for information, and give us lots of information. We aggregate and
examine everything."

IMPA is charged with rooting out the sources of funding for terrorism, working together with the National Bureau for Counter Terror Financing of Israel (NBCTF)
in the Ministry of Defense, which is the coordinating body of all activities to thwart terror financing, the Shin Bet, Military Intelligence Directorate (AMAN),
and all other relevant intelligence and security agencies.
</item 186>

<item 187>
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
</item 187>

<item 188>
WebSummit derailed by founder’s public fight with those supporting Israel in Hamas conflict (TechCrunch, 2023-10-16T21:14:56+00:00)
It omitted the events (and casualties) of the weekend.

That stirred debate, but Cosgrave didn’t acknowledge that the numbers were out of date or comment about the attacks in Israel. He instead proceeded, over the
next several days — between posts about Qatar, political comments related to Ireland, and rugby reactions — to put out several more posts, all highlighting the
opinion that Israel was taking an unjust approach.

As the posts racked up a range of alarming and extreme responses on both sides of the argument, Cosgrave doubled down. On Friday, he noted he was “shocked by
the rhetoric and actions of so many Western leaders” in supporting Israel. But as attention mounted, the rejections to Web Summit started, too.

Some of the highlights (or I guess you could say, lowlights):

David Marcus said he would never again attend, sponsor or speak at another Web Summit event. “Saddened by your ill-informed stance. You could’ve taken a more
nuanced one, condemning these atrocities and calling for restraint.
</item 188>

<item 189>
"There are no sacred numbers" (Globes English | Israel Business Arena, 2023-10-12T18:50:29+00:00)
The first week of fighting in the bitter war in Israel’s south is almost over, with the financial markets trying to gauge the damage that the Israeli economy
will sustain. Clearly, we are talking about a very significant event, but the fog of war makes it hard to estimate its full consequences. The main index on the
Tel Aviv Stock Exchange, the Tel Aviv 35, fell 6.4% over the week.

Prof. Leo Leiderman, chief economic adviser at Bank Hapoalim and a professor of economics at Tel Aviv University, sets out for "Globes" his proposals for
rehabilitating the economy and repairing the damage that the war will cause.

What has been going through your mind in these first days of the war?

"What most preoccupies me is not the economy but concern for the families of the soldiers, the wounded, and the captives, and solidarity with them. I have four
relatives from Kibbutz Nir Oz who are still missing, and we have no information about them.
</item 189>

<item 190>
Israel's prince of public diplomacy (Globes English | Israel Business Arena, 2023-12-03T12:50:26+00:00)
Everyone knows that even if they are not affiliated with Hamas, they are not free to present the full truth, because they are not allowed to. There is not a
single photo of a terrorist, there is not a single photo of a missile being launched from a densely populated area, from a mosque or a school, not even a single
photo from the Hamas tunnels under Shifa. Why? Because these reporters, even if they are not explicitly on the side of Hamas, operate under a dictatorial regime
and cannot provide the information even if they wanted to. And it is very important to continue reminding the world how much the information that reaches them
is biased and does not reflect reality."

Despite all this, Levy feels he must stress that not everyone is against us. "I don't want to give the impression that all the interviewers are hostile and
every question is delusional. Absolutely not. I have many interviews with reporters who understand what is happening here and simply want to get information and
hear the Israeli side, which is completely legitimate."
</item 190>

<item 191>
Dissecting impact of Israel-Hamas conflict on markets  (Business Line, 2023-10-14T15:20:36+00:00)
For security reasons, Israel has already told Chevron to shut down its offshore energy platform.

The Middle East crisis brings back memories of the Arab oil embargo of 1973, when OPEC cut oil to supporters of Israel. It used to account for 50 per cent of
the oil production back then. Although non-OPEC production has picked up and OPEC contribution is lower at 32 per cent, it is still sizeable to take oil prices
higher. A 10 per cent rise in crude price will result in global inflation being 0.4 percentage points higher next year.

The war may also impact Suez Canal trade, which is a key maritime route between Asia and Europe and accounts for 12 per cent of global trade by value and much
larger by volume; also 5 per cent of world oil trade.

As things stand today, trade may not yet be impacted through the Strait of Hormuz, which lies between Oman and Iran.
</item 191>

<item 192>
Israel’s startup ecosystem: down but not out (TechCrunch, 2023-10-13T19:10:07+00:00)
Undoubtedly, those numbers are all going to be significantly lower this year, not least because the disruptions of this war are coming directly on the heels of
a major protest movement.

The tech industry led opposition to the government’s bid for judicial reform. Even before the fighting started, it was voting with its feet, and some companies
and investors are already refusing to do business in the country with the prospect of the reforms getting pushed through. (That effort, in turn, has been
brought to a halt: People on the two sides of that debate are now standing together for what they see as the significantly bigger fight and threat.)

Even before last weekend’s assault, startup investment in Israel was way down from the prior year. As TechCrunch’s Anna Heim reported in July, “With a
provisional tally of $3.2 billion for the first half of the year, funding activity in Israel dropped by 73% compared to the same period in 2022, IVC data
shows.” Other countries and regions have reported similar declines in their private-market capital flows this year.
</item 192>

<item 193>
Israel's blockade of Gaza means that a region the size of Philadelphia faces a real risk of starvation, says Peace Studies scholar (Fortune,
2023-10-13T19:50:48+00:00)
Some Republican politicians have said that UNRWA has “cozied up” to Hamas. And an internal UNRWA ethics committee has accused top staff at the agency of “sexual
misconduct, nepotism, retaliation … and other abuses of authority” that created a toxic work environment.

Meanwhile, since the war between Israel and Hamas began on Oct. 8, more than 1,500 Gazans have been killed and more than 5,300 injured, while Hamas attacks have
killed more than 1,300 people in Israel and injured about 3,200 others.

International aid groups and European Union officials have called for a humanitarian corridor to be set up in Gaza – meaning a protected path specifically for
civilians, aid workers and necessary basic items to pass through safely back and forth from Gaza to Israel and Egypt. So far, there are no clear plans for such
a protected pathway.

Topher L. McDougal is Professor of Economic Development & Peacebuilding, University of San Diego.
</item 193>

<item 194>
Israel thwarts Hamas on the financial battlefield (Globes English | Israel Business Arena, 2023-11-19T19:05:30+00:00)
Two weeks into the war, the Israel Money Laundering and Terror Financing Prohibition Authority (IMPA) received secret intelligence information from two European
countries that warned: "A large, well-known organization is raising funds for Hamas through posts on social networks, and fintech company platforms outside
Israel, under the guise of donations to Gaza residents." The information included the name of the organization, its fundraising methods, and the identity of the
entities behind it. Their concern was that, within days, the millions of dollars raised would go directly to the military arm of Hamas. In a swift joint
international action, at IMPA’s request, one of the European countries blocked the organization’s money pipeline by immediately freezing its financial
activities.

"We are talking about a matter of minutes here. From the moment the authorities in Europe received the information, and we requested the money be blocked, with
no court orders or delay, they blocked the transfer of millions of dollars to one of the most active organizations, and from it to Hamas.
</item 194>

<item 195>
Israel's prince of public diplomacy (Globes English | Israel Business Arena, 2023-12-03T12:50:26+00:00)
Lies continue to echo

In recent weeks Levy, and all Israel's spokespeople and volunteers in the National Public Diplomacy Directorate, headed by Moshe Aviv, have been working around
the clock. "We try to be available 24/7. Last Friday I was interviewed at six in the morning and I finished with a CNN interview the following morning at 2am.
There was a Saturday when I did four interviews with the BBC and it's not just me. Mark Regev is doing interviews at all hours of the night as well as Tal
Heinrich in the US who is being interviewed non-stop in prime time. I am part of an amazing team of professionals.

"The work is being done in collaboration with Israel Police, the Ministry of Foreign Affairs, the IDF Spokesperson, the Israel prisons Service, the Shin Bet,
the National Security Council and the Ministry of Diaspora Affairs, which is responsible for producing items for digital channels.
</item 195>

<item 196>
ASX set to rise ahead of inflation report after big tech lifts Wall Street (The Sydney Morning Herald, 2023-10-24T20:05:06+00:00)
Rising rates have made already stretched big tech valuations look increasingly expensive, with the group remaining the most-crowded trade among fund managers,
according to Bank of America. That’s prompted some investors to pay up for protection against a sell-off in Alphabet and Microsoft — two of the handful of
heavyweights responsible for all of the S&P 500 Index’s advance this year. The pain in long-duration growth stocks, fuelled in recent weeks by a relentless
surge in Treasury yields, is finally on the verge of subsiding. The yield on 10-year Treasuries was little changed at 4.85 per cent overnight. Oil closed at the
lowest in more than a week amid signs the crude market’s tightness has slackened and the Israel-Hamas war will remain contained for the time being. West Texas
Intermediate extended Monday’s drop with a 2.2 per cent fall to $US83.59 a barrel, paring most of the gains made after Hamas’ attack on Israel on October 7.
</item 196>

<item 197>
Israel's prince of public diplomacy (Globes English | Israel Business Arena, 2023-12-03T12:50:26+00:00)
Back in October few people had heard of Levy. But now sitting in a café in the Azrieli Mall in Tel Aviv to be interviewed by "Globes," passersby clearly
recognize him and some even stop to take a selfie with him.

To filter out the bullshit

In recent weeks, interviews with Levy have gained massive exposure worldwide and the Israeli public has embraced the eloquent and quick-witted spokesperson who
has been articulating Israel's point of view so admirably, with his English accent. With degrees from both Oxford and Cambridge, Levy received the greatest
exposure in an interview with UK Sky News presenter Kay Burley, who asked him whether the fact that Israel is willing to release 150 Palestinian prisoners in
exchange for 50 Israeli hostages indicates that Israel thinks that Palestinian lives are worth less.

Levy's spontaneous, shocked response saw his eyes open wide with surprise and his eyebrows shoot up. But within a second he had regained his composure and
explained that Israel would release one Palestinian for each Jewish hostage if it could.
</item 197>

<item 198>
Israel thwarts Hamas on the financial battlefield (Globes English | Israel Business Arena, 2023-11-19T19:05:30+00:00)
"Many countries felt this had nothing to do with them, that it wasn’t their struggle. The international and US mobilization, the task force we founded, the fact
that the financial sector abroad suddenly wants to accept the Israeli announcements about the terror entities and people involved, receive intelligence from
Israel, and cooperate with us is all only because of October 7. Everyone understands that ‘The West is next’ isn’t an empty statement. This event is the one to
make the countries of the world understand they must fight effectively against terror financing, that they need to block Iran effectively."

IMPA is trying to convey these messages to the member nations of the Financial Action Task Force (FATF), an international body to combat money laundering and
terror financing. "We are working very hard on isolating Iran in matters of terror financing. But it’s still a cash economy and it is very, very difficult to
stop the financing of Hamas, Hezbollah, and Islamic Jihad.
</item 198>

<item 199>
Office rents in Israel stay firm - for now (Globes English | Israel Business Arena, 2023-12-03T15:15:32+00:00)
Companies began to check every investment. Along with this, interest rates rose and inflation is rampant all over the world. We are not a bubble. Above all
this, comes the war. However, in general, real estate works in waves and the wave will come again."

The war: "I expected a longer stoppage"

Natalie Marshall, the owner of Marshall Strategic Real Estate marketing talks about a restored interest in offices. "I expected there to be a longer stoppage in
the office market. There was a stoppage of office marketing for a month, but about two weeks ago movement recommenced. There is also seasonality in the office
sector - in July-August and during the holidays every year there is a stoppage.

"In my opinion, in an ironic way, all of us in the public have now realized that we have nowhere to go and we only have one country. In the last six months,
with the protests and the reform, people did not know what to do and even thought of leaving.
</item 199>

<item 200>
Sources: Palo Alto in advanced talks to buy Talon and Dig in a $1B security sweep (TechCrunch, 2023-09-26T22:43:47+00:00)
(We understand that there appeared to be others previously looking at both.)

Dig’s efforts in securing data in the cloud, working across fragmented data across multiple clouds, taps into a growing area of the market — cloud spend is one
of the only other areas where budgets are not being curtailed right now. It’s a very crowded field, but also a prime opportunity to emerge as a leader in
matching solutions to how companies are actually working in the real world.

In contrast, Talon’s focus on the concept of an enterprise browser — a platform for large organizations to operate all of their apps and services, built from
the ground up with security in mind — is still relatively new in the market, but it has already started to catch on big with customers and competitors (Island
is another company in the same space, so that’s another one to watch).

“They’re creating a new category that has the potential of being bigger than endpoint security altogether,” one source said. “They’re reinventing the operating
system.”
</item 200>
=== END ITEM id=319666a620796fe2 ===
