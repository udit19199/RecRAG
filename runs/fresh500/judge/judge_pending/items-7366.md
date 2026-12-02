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

=== ITEM id=28100f6a88321b88 ===
Gold sentences and facts:
Sentence 0: This breakthrough, documented in the November 24 issue of Science Advances, heralds a new chapter in the understanding of cancer.
  Fact 0.0: A breakthrough was documented in the November 24 issue of Science Advances.
  Fact 0.1: The breakthrough heralds a new chapter in the understanding of cancer.
Sentence 1: His children, Bella Scalera and Luca Scalera, who now are first-year students in college and in high school, have been involved from the get-go.
  Fact 1.0: Bella Scalera and Luca Scalera are children of a person mentioned in the article.
  Fact 1.1: Bella Scalera and Luca Scalera are now first-year students in college and in high school.
  Fact 1.2: Bella Scalera and Luca Scalera have been involved from the get-go.

Retrieved items:
<item 1>
How the conspiracy-fueled Epoch Times went mainstream and made millions (Hacker News, 2023-10-16T03:41:24+00:00)
Anti-vaccine activist and presidential candidate Robert F. Kennedy Jr. calls The Epoch Times a daily read, among his most trusted news sources. “They have a
real bias against China, but on other reporting, they’re very courageous and it’s real journalism,” Kennedy said in an interview with NBC News this summer.

In July, Rep. Ralph Norman, R-S.C., recited the history of The Epoch Times into the congressional record. “This is all about one word: freedom,” Norman said.

The Epoch Times has yet to throw its weight behind a candidate for 2024, but heading into the election cycle, it is moving into new and bigger office spaces and
production studios in California, hiring mainstream news veterans who are not affiliated with Falun Gong, and revving up an ad-buying blitz.

“They achieved the goal,” said Brendan Steinhauser, a Texas-based Republican strategist hired by The Epoch Times in 2018 to open doors to conservative
politicians and players.
</item 1>

<item 2>
EU commissioner sidesteps MEPs’ questions about CSAM microtargeting (TechCrunch, 2023-10-25T21:02:44+00:00)
In a blog post ahead of today’s hearing — which deploys a crisis-PR-esque headline claim of “setting the record straight” — she criticized the article as “a
series of insinuations looking for a home”; claiming it paired an outline of “a selection of meetings I had, of events I attended, or conferences I addressed”
with “a conspiratorial tone” in an attempt “to create the impression of financial influence where there is none”.

Fotiadis was asked by the LIBE committee about the accusation that the journalists had, essentially, been spreading disinformation — and specifically whether he
believed Johansson and the Commission’s response to it amounted to a restriction on media freedom. He responded by saying he did not think that was the case.
But went on to express surprise at how the Commission had reacted to the scrutiny — to its instinct to deploy “spin-doctor” tactics to try to discredit the
article, rather than engaging with the substance of the concerns being raised.
</item 2>

<item 3>
Connecticut moms prowl neighborhood as zombies to raise money for breast cancer research (FOX News - Lifestyle, 2023-10-28T11:00:24+00:00)
They select a theme and music, a mashup that always includes Michael Jackson’s "Thriller." They also work with professional choreographers and finetune their
costumes.

"There's a lot of planning that goes into place and there's a lot of commitment and hard work, but it pays off," Garin said.

CALIFORNIA WOMAN WITH STAGE 4 BREAST CANCER DENIED MAMMOGRAM AT AGE 29: 'I'LL BE FIGHTING FOREVER'

"We're all working moms and we all have kids and lacrosse tournaments and baseball tournaments. And so, you know, we try to weave it all in," she added.

Costume design and make up are a big part of the experience.

"We have a couple of Mombies who are very talented in the makeup world," Garin said.

"Before the show, we'll get together in groups and help each other," she added. "Nobody does makeup on their own."
</item 3>

<item 4>
Ozempic, Wegovy may be linked to stomach paralysis and other digestive issues in large-scale study (FOX News - Health, 2023-10-07T09:30:42+00:00)
"Novo Nordisk stands behind the safety and efficacy of all of our GLP-1RA medicines when used consistent with the product labeling and approved indications."

CLICK HERE TO GET THE FOX NEWS APP

Novo Nordisk continued, "With respect to the study, as the authors acknowledge, the study has limitations, including potential confounding by indication and by
other factors."

The company added, "It is also important to note that the study analyzed data collected during the period between 2006 and 2020. During this time, Wegovy was
not on the market; Saxenda was first approved in December 2014. In addition, Victoza was FDA-approved in January 2010 and Ozempic was FDA-approved in December
2017."

Daniella Genovese of Fox News Digital contributed to this report.
</item 4>

<item 5>
Tesla ‘digs its own grave with the Cybertruck,’ Convoy collapses and Rivian scores a win at Rebelle (TechCrunch, 2023-10-22T19:15:29+00:00)
Other deals that got our attention . . .

Hayden AI, an AI and geospatial analytics company, raised $53 million in a Series B funding round led by the Drawdown Fund. The company’s tech is being used by
government agencies to enforce traffic violations that obstruct transit buses and capture data to help increase ridership and improve traffic efficiency.

Commercial fleet insurance startup Nirvana Insurance has raised a $57 million Series B to expand its big data platform, hire new staff and grow its business in
the trucking industry. Lightspeed Venture Partners led the round, with General Catalyst and Valor Equity Partners also participating. The round doubles
Nirvana’s valuation to more than $350 million post-money.

Supply chain logistics company Transfix raised a $40 million Series F. The company is backed by New Enterprise Associates, G Squared and Canvas Ventures.

EV charging company Wallbox has acquired the operations and assets of German-based EV charging solutions company ABL for €15 million.
</item 5>

<item 6>
Meta and IBM form an AI Alliance, but to what end? (TechCrunch, 2023-12-05T13:58:12+00:00)
In addition to academic partners such as the University of Tokyo, UC Berkeley, the University of Illinois, Cornell and the aforementioned Imperial College
London and Yale, Sony, ServiceNow, the National Science Foundation, NASA, Oracle, the Cleveland Clinic and Dell have pledged their participation in some form.

MLCommons, the engineering consortium behind MLPerf, the benchmarking suite used by major chip manufacturers to evaluate their hardware’s AI performance, is
also a founding AI Alliance member. So are LangChain and LlamaIndex, two creators behind some of the more widely used tools and frameworks for building apps
powered by text-generating AI models.

But without the participation of so many major AI industry players — and lacking deadlines or even concrete objectives — can the AI Alliance succeed? What would
success look like, even?

Beats me.

The vast number of competing interests — from healthcare networks (Cleveland Clinic) to insurance providers (Roadzen) — won’t make it easy for the Alliance’s
members to coalesce around a single, united front.
</item 6>

<item 7>
The best shows to stream in December (The Sydney Morning Herald, 2023-11-30T22:00:00+00:00)
Fresh from Wolf Like Me, Edgar Ramirez plays Macchiarini, while Mandy Moore (This is Us) is Benita Alexander, the journalist who got dangerously close to the
truth. November highlights: The final season of groundbreaking Canadian comedy Sort Of confirmed it as an under-the-radar gem, Scrublands was a tight Australian
crime thriller, and science-fiction fans got a spin-off with Orphan Black: Echoes. Amazon Prime Alan Ritchson returns in Reacher. Credit: Amazon Prime My top
Amazon Prime recommendation is Reacher (December 15). I am much heartened by the star of this American action series, Alan Ritchson, who decided that, despite
looking like an absolute unit in the show’s first season, he nonetheless needed to add even more muscle for these new episodes to convincingly depict Jack
Reacher.
</item 7>

<item 8>
‘Is this worth it?’: The difficult questions the Shameless founders have had to ask each other (The Age, 2023-10-07T18:00:00+00:00)
Michelle Andrews (left) wears Venroy linen knitted cross back dress, $200. Zara McDonald (right) wears Venroy draped jersey top, $160, Venroy draped jersey
skirt, $200. Both wear Converse shoes, $130, from Hype DC. Credit: Hugh Stewart For the first 10 months, Shameless was a weekend project, the podcast researched
and recorded around the pair’s other jobs. In those early days, McDonald and Andrews were self-funded, buying their own podcasting equipment and spending just
$70 to print advertising flyers. Even now, McDonald and Andrews have never taken on any outside investment. Profitable from day one, Shameless Media now has 11
staff.

Advertisement

On the Sunday Life photo shoot in Sydney, the two friends’ support for each other is as obvious as it is genuine. Together, they discuss outfit choices and
every comment from either woman about not being able to make a particular item of clothing work is enthusiastically refuted by the other.
</item 8>

<item 9>
How the conspiracy-fueled Epoch Times went mainstream and made millions (Hacker News, 2023-10-16T03:41:24+00:00)
With the new bedfellows came a new revenue stream. Though Falun Gong practitioners had been a reliable source of small donations in previous years, in 2020 the
group started to receive gifts and grants from big money conservative donors.

While The Epoch Times is not required to list its donors, it reported $8.4 million in revenue from contributions and grants in 2020 and 2021. Tax documents from
that period filed by scores of donors, accessed through ProPublica’s nonprofit explorer, show some of those funds came from conservative donors and foundations.

In 2021, The Epoch Times received $55,750 from the National Christian Charitable Foundation, which connects anonymous donors with Christian causes, and $31,000
from Donors Trust, a fund for conservative and libertarian donors. Smaller donations came from individuals — real estate agents, investors and surgeons among
them — and small family foundations, most of which support right-wing causes, including evangelical Christian groups, anti-vaccine groups and far-right media
organizations.
</item 9>

<item 10>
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
</item 10>

<item 11>
Merck, Novo Nordisk, Gilead, Biogen and more: Here are the investment opportunities in global Big Pharma (Business Line, 2023-11-18T14:00:36+00:00)
The link to join the mAB and the toxin makes ADCs a three-part drug.

The three parts involved in this process, along with the fact that several mABs are available, have opened the ADC market. Compared to mABs, ADC market is
dominated by smaller players. Gilead acquired Immunomedics for $20 billion for its leading ADC - Trodelvy; Roche’s leading drug trastuzumab (Herceptin) for
breast cancer is now paired with a cytotoxin and branded as Kadcyla, which is expected to generate peak sales of $3-4 billion over the next two years. Merck
paid $4 billion in upfront payments to Daiichi Sankyo to collaborate on ADC. The US FDA has approved 10 ADCs for cancer treatment, and more than 80 ADCs are
under clinical trials.

Another route of targeting cancer cells is CAR-T therapies.
</item 11>

<item 12>
Sam Altman backs teens’ startup, Google unveils the Pixel 8 and TikTok tests an ad-free tier (TechCrunch, 2023-10-07T20:15:26+00:00)
On Equity this week, the crew talked about the SBF trial; deals from VR firms Rainforest, At One Ventures, Section 32 and Greylock, where venture funding has
declined; and how Fearless Fund, a firm founded to invest in women of color, is being barred from awarding grants to Black women founders.

Meanwhile, Found featured Esther Rodriguez-Villegas from Acurable, a medical device company that makes patient-friendly wearable devices to diagnose and manage
respiratory conditions at home. As a career-long academic, Rodriguez-Villegas talks about how she never intended to be a founder until she learned about how the
currently available medical devices make it extremely difficult to detect and treat diseases like sleep apnea and epilepsy.

And over on Chain Reaction, Jacquelyn did a crossover episode with Alex about the SBF trial.
</item 12>

<item 13>
Sam Altman backs teens’ startup, Google unveils the Pixel 8 and TikTok tests an ad-free tier (TechCrunch, 2023-10-07T20:15:26+00:00)
Jacquelyn has been on the ground at the Southern District of New York courthouse, listening in to the trial in the same room as Bankman-Fried, so there was lots
to talk about.

TechCrunch+

TC+ subscribers get access to in-depth commentary, analysis and surveys — which you know if you’re already a subscriber. If you’re not, consider signing up.
Here are a few highlights from this week:

Inside the SBF trial: Rebecca and Jacquelyn report on the second day of the SBF and FTX trial. The prosecution painted Bankman-Fried as someone who knowingly
committed fraud to achieve great wealth, power and influence, while the defense countered that the FTX founder acted in good faith, never meant to commit fraud
or steal and basically got in over his head.
</item 13>

<item 14>
A tale of two research institutes (TechCrunch, 2023-10-01T13:51:56+00:00)
Three years later, Pratt was named TRI’s CEO. Raibert continued as Boston Dynamics’ CEO until 2019, handing the reins over to longtime employee Rob Playter, who
managed the company’s shift to more commercial pursuits. Last year, Raibert (who still serves as BD’s chairman) founded the Boston Dynamics AI Institute. The
organization has a lot in common with TRI. Both are dedicated to pure research, with the backing of two major automakers (Toyota and Hyundai).

I recognize that “pure research” is a bit of a loaded term. The concept is certainly a hopeful one: finding a method that can sustain research outside of the
pressures of academia and corporate R&D.

Asked whether there is pressure from Toyota to productize, Pratt says, “There actually is not, and I’m not saying that just to be nice. I think one of the great
things about companies that have existed for long times is that this isn’t the first time that they’ve done R&D.
</item 14>

<item 15>
Woman switched at birth spends holidays with birth mom after decades-long search: 'Feel at peace' (FOX News - Lifestyle, 2023-12-15T09:30:54+00:00)
"I’ve spent a lot of time dealing with the healing part of it," Bazella said.

"I think it kind of gives people hope that miracles are still going on, and the world needs to hear that right now. So that’s part of the reason I’ve stepped
out and told my story now."

HOLOCAUST SURVIVOR IS FINALLY REUNITED WITH THE FAMILY THAT SAVED HIS LIFE

When Bazella was five years old, her parents, Walter and Ila Peterson, told her she was adopted.

"I finally feel at peace with everything, which is really nice." — Diane Bazella

That was the start of her quest to locate her birth parents, and in the 1980s she did just that.

Bazella spent the next 39 years trying to bond with the woman whose name appeared on her birth certificate as well as those she thought were her biological
family.

"I'm thinking I found my birth parents and my half-siblings," Bazella said.
</item 15>

<item 16>
‘Is this worth it?’: The difficult questions the Shameless founders have had to ask each other (The Age, 2023-10-07T18:00:00+00:00)
Save Log in , register or subscribe to save articles for later. Save articles for later Add articles to your saved list and come back to them any time. Got it
Normal text size Larger text size Very large text size This story is part of the Sunday Life October 8 edition. See all 13 stories . Nine years ago, Michelle
Andrews and Zara McDonald were both 20 and working entry-level jobs in Melbourne at women’s media company Mamamia. Covering late shifts, often on weekends,
they’d regularly share an Uber home. A friendship soon grew out of their shared love of pop culture. “We’d be watching the same TV shows and listening to the
same podcasts,” says Andrews, now 29. Their back-seat chats eventually led to an idea: Shameless – “a pop culture podcast for smart people who love dumb stuff”.
The story of how they came to leave Mamamia – after having their idea rejected at the final hour – has been told many times.
</item 16>

<item 17>
‘Is this worth it?’: The difficult questions the Shameless founders have had to ask each other (The Age, 2023-10-07T18:00:00+00:00)
Michelle Andrews wears Friends With Frank “Marlowe” blazer, $549, and “Sabine” trousers, $399. Veja shoes, $240, from Hype DC. Credit: Hugh Stewart In many
ways, the relationship between Shameless Media and its audience is much like that between the friends. It began with a shared interest in celebrity gossip and
TV shows, before moving into more personal recommendations of books and podcasts, until eventually reaching the stage where life’s most personal questions can
be asked and answered. Ask Shameless, which lands in more than 64,000 subscriber inboxes each Friday, answers reader questions about work, dating, friendship
and more. The best of these advice columns have been published in a new book, 4am: Answers to the conundrums that keep you up at night. Andrews and McDonald’s
second book feels markedly different to their first, The Space Between.
</item 17>

<item 18>
Connecticut moms prowl neighborhood as zombies to raise money for breast cancer research (FOX News - Lifestyle, 2023-10-28T11:00:24+00:00)
"People wonder, ‘Oh, are you a Mombie? Are you guys dancing?’ It's fun. Even my own kids don't know what songs we’re dancing to each year. I think the mystery
of it gets people enticed."

"Putting the fun in it was always the key." — Tom Scalera

On Halloween night, the Fairfield Beach neighborhood comes alive as housewives, movie stars, socialites, prisoners, school girls, cheerleaders, soldiers and
cooks — all turned to zombies — emerge from ordinary homes and put on a spectacular show.

"We dance four or five times that night or as many times as people show up," Garin said.

BREAST CANCER BREAKTHROUGH: AI PREDICTS A THIRD OF CASES PRIOR TO DIAGNOSIS IN MAMMOGRAPHY STUDY

"They start sitting on the lawn of the people across the street.
</item 18>

<item 19>
The new, ‘efficient’ Spotify has a very different approach to podcasting (The Verge, 2023-10-25T16:10:29+00:00)
Wondery, which is owned by Amazon, will make many of its podcasts available on three new channels on Freevee, an ad-supported video streaming service also owned
by Amazon that was formerly known as IMDb TV (yes, Amazon owns IMDb, too).

On October 31st, Freevee will launch three dedicated Wondery channels: a flagship channel focused on entertainment programming like Baby, This is Keke Palmer,
Business Wars, and American Scandal; Exhibit C, which will feature true crime shows like This is Actually Happening, Dr. Death, and Morbid; Wondery; and Wondery
Sports, with shows including Don’t Call It a Comeback and Gladiator. The visuals will be a mix of on-camera recordings, animations, and show art — but I
wouldn’t bank on that being the main draw.

It’s an interesting strategy for discovery, though I am not sure how replicable it is beyond Amazon.
</item 19>

<item 20>
Founders, are events useful? (TechCrunch, 2023-10-13T19:05:37+00:00)
Third-party Reddit app Narwhal says it hopes to survive Reddit’s app purge with a subscription plan.

Apropos “getting together,” Amanda reports that VidCon is still kickin’. For the first time, the conference hosted an industry leadership summit, where creator
economy experts and creators could hash out their grievances with the state of the business and share ideas to make the job of a creator more sustainable. That
makes sense, unlike creators raising venture capital: It’s so eye-wateringly hard to make money as a creator, I’d love to see the pitch that convinces a VC to
cut a check to a creator, with a realistic expectation of a venture-scale return.

Maybe they were hiding behind the sofa?: Sarah reports that Mastodon actually has 407K+ more monthly users than it thought — and it seems like Twitter has a lot
more traffic than Musk said. Still, the peak now is about the same as it was a decade ago, and it’s unclear what the social platform can do to encourage more
growth.
</item 20>

<item 21>
Cavefish provide clues to the keto diet’s effect on autism-like behavior (Advanced Science News, 2023-11-01T08:00:00+00:00)
Surprisingly effective

Again, Yoshizawa was a bit skeptical. “I doubted it at first,” he said. “I didn’t think it was going to work, but it did.”

In the experiment, cavefish where fed the same ketogenic milk provided to human patients, albeit with a few modifications for fish consumption, and their
behavior was monitored. As a comparison, a type of A. mexicanus fish that lives in rivers and not caves were also tested.

The surface fish do not display the same autism like behaviors as their cave dwelling relatives. In the presence of other surface fish, individuals will begin
to follow each other and swim together, something rarely seen in cavefish, Yoshizawa said. The surface fish also do not do the repetitive behavior of swimming
in circles.

Using these fish as a comparison, Yoshizawa and his students watched and waited. Amazingly, after a month of the ketogenic diet, the cavefish began to act like
the more social surface fish.
</item 21>

<item 22>
'We know far more about the deep ocean than the moon or Mars,' says explorer Jon Copley (Live Science: The Most Interesting Articles, 2023-09-28T11:01:16+00:00)
The shorter format is an opportunity to focus and update the information — there have been quite a few discoveries in lots of different aspects of deep sea
biology since I wrote "Ask an Ocean Explorer."

We know far more about the deep ocean and its inhabitants than about the moon or Mars, says Jon Copley. (Image credit: Giordano Cipriani via Getty Images)

SP: Research has made great strides in recent years, I'm sure. What are some of the most exciting, new discoveries you discuss in the book?

JC: We're finding out a lot more about how deep sea animals interact with each other and their environment. An area where we've seen a lot of interesting papers
over the past five years has been in sensory ecology — realizing how animals perceive their environment, how they respond to that, how they avoid being seen by
predators... It was nice to bring some of those together in a couple of the chapters.
</item 22>

<item 23>
Charlie Sheen is 'single dad' to twins, follows John Travolta, Liam Neeson raising kids solo (FOX News - Entertainment, 2023-12-17T10:00:59+00:00)
But now, as he's preparing for a return to television and focusing so much on parenting, things seem to be looking up.

Fox News Digital takes a look at other celebrity fathers who have raised or are raising their children on their own.

John Travolta

John Travolta and Kelly Preston were married in 1991, and they had three children together: Jett, who died at 16 in 2009; Ella, 22; and Benjamin, 13. Preston
passed away in 2020 after battling breast cancer.

In 2021, Travolta appeared on Kevin Hart's interview show "Hart to Heart" and shared an intimate conversation he had with Benjamin about the loss of his mother,
recalling, "(Ben) said to me once, 'Because mom passed away, I'm afraid you're going to.' I said, 'Well, it's a very different thing.' And I went through the
differences about my longevity and her limited life."
</item 23>

<item 24>
Mayo Clinic sees AI as 'transformative force' in health care, appoints Dr. Bhavik Patel as chief AI officer (FOX News - Health, 2023-10-10T09:30:18+00:00)
AS AI SHOWS UP IN DOCTORS' OFFICES, MOST PATIENTS ARE GIVING PERMISSION AS EXPERTS ADVISE CAUTION

"This model uses data from chest CT exams — often conducted for unrelated health issues, such as COVID or lung nodules — and identifies future heart disease
risk, which unfortunately even expert physicians can't discern from the scan," he said.

"The model helps cardiologists prevent potential heart attacks rather than treating them reactively."

Mayo Clinic has also developed AI models that predict the prognosis of patients with diseases such as colon cancer , detect risks of future cancers using
existing medical records, and predict 30-day hospital readmission or hospital-acquired infections, Patel said.

"AI can pinpoint details that make a significant difference in diagnosis and treatment."

"Our focus is not only to develop these AI models, but to ensure that the benefits of these models reach patients swiftly," he added.
</item 24>

<item 25>
Charlie Sheen is 'single dad' to twins, follows John Travolta, Liam Neeson raising kids solo (FOX News - Entertainment, 2023-12-17T10:00:59+00:00)
CHARLIE SHEEN'S ‘SURREAL’ TV RETURN COMES AFTER HE COMPARED DRUG, ALCOHOL ADDICTION TO ‘DEMONIC POSESSION’

Mueller's rep declined to comment on the situation to Fox News Digital.

Sheen, who also has three daughters — one with a high school sweetheart and two with ex-wife Denise Richards — called his sons "really cool, really smart and
really funny," but admitted they do have a bit of a problem "worshiping their devices."

He laughed, "Although on the flip side, when they're doing that it gives me a little time to not be dragging them all over the city. But I also feel like the
screens detract them from having other opportunities to expand their minds in other areas."

Sheen went through his own period of addiction several years ago — Richards famously took the twins in at one point when Sheen and Mueller were both deemed
incapable of caring for them.
</item 25>

<item 26>
Mayo Clinic sees AI as 'transformative force' in health care, appoints Dr. Bhavik Patel as chief AI officer (FOX News - Health, 2023-10-10T09:30:18+00:00)
ARTIFICIAL INTELLIGENCE HELPS DOCTORS PREDICT PATIENTS’ RISK OF DYING, STUDY FINDS: ‘SENSE OF URGENCY’

It’s important to protect data privacy and security as well, Patel noted, due to the large amounts of information that must be fed to AI models.

While AI's capabilities are "immense and ever-growing," Patel emphasized that AI’s role is to be an ally.

CLICK HERE TO SIGN UP FOR OUR HEALTH NEWSLETTER

"Humans caring for humans is the bedrock of health care — AI strengthens that foundation, but doesn’t replace it," he said.

"AI can offer insights and assist in decision-making, but human touch, intuition and empathy cannot be replicated by algorithms."

CLICK HERE TO GET THE FOX NEWS APP

While AI promises a "new frontier" in health care — Patel calls for a balance of "enthusiasm and caution."
</item 26>

<item 27>
How the conspiracy-fueled Epoch Times went mainstream and made millions (Hacker News, 2023-10-16T03:41:24+00:00)
Epoch Times representatives also deny an affiliation with Falun Gong, despite the two groups’ clear financial and organizational ties: The Epoch Times board
members and most staff are Falun Gong practitioners. The nonprofits behind The Epoch Times and Friends of Falun Gong, the movement’s advocacy organization,
share executives and provide grants and services to each other, according to tax filings. And the newspaper, along with a digital production company and the
heavily advertised dance troupe Shen Yun, make up a nonprofit network that the leader of the religious movement calls “our media.”

Li Hongzhi during an interview in New York in 1999. Henny Ray Abrams / AFP via Getty Images

In 2009, Li Hongzhi came to speak to his followers, volunteers who worked at The Epoch Times’ offices in Manhattan. Li’s instructions for the group were simple.
They needed to reach people outside of the Falun Gong religious community. And they needed to make money. A lot of it.
</item 27>

<item 28>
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
</item 28>

<item 29>
We could end the AIDS epidemic in less than a decade. Here's how. (Live Science: The Most Interesting Articles, 2023-12-01T12:00:17+00:00)
And even if better drugs are widely available, "children are not going to be able to access antiretroviral therapy in a vacuum," said Dr. Anjali Sharma , a
professor of medicine who now studies complications of HIV at the Albert Einstein College of Medicine in New York and has studied ART adherence in different
settings.

"The pediatric care really has to be integrated with other services, potentially the mom's treatment or things that are going to work with the family as a
unit," she said.

Related: Kids under 5 with HIV are dying at high rates. Here's why.

The science is a first step, but access is what will translate its true potential and value. Quarraisha Abdool Karim, CAPRISA

Hitting the 95-95-95 target will also require better reaching teen girls and young women, especially with prevention and testing.
</item 29>

<item 30>
Could CRISPR cure HIV someday? (Live Science: The Most Interesting Articles, 2023-11-30T21:34:30+00:00)
Now, they're testing their EBT-101 targeting strategy in humans in an early-stage clinical trial that primarily focuses on the safety of the treatment. Initial
results from three treated patients showed no toxic effects or serious adverse events. All of the patients' HIV is currently suppressed with cART.

"The initial safety results are promising because no adverse outcomes have been observed to date," said Hope, whose lab studies the mechanisms behind HIV
infections. "But more time is needed to be sure because of the way genetic off-target mutations can take years to manifest into complications," he added.

Off-target effects of CRISPR refer to when the CRISPR molecule alters DNA at sites other than those targeted. These unintended snips have long been a worry for
researchers designing CRISPR treatments, so they'll be something to watch for with EBT-101, especially since the treatment targets multiple sites in the genome
.
</item 30>

<item 31>
The Blueprint of Regeneration: Scientists Discover How to Turn Stem Cells’ Fate (Revyuh Media, 2023-11-24T19:00:00+00:00)
For Colozza, these organoids were a window into how Rnf43 and Daam1 influence the intricate interplay between the renewal and differentiation of stem cells in
the gut.

“We found that when we knock-out Rnf43 or Daam1, the organoids grow into tumor-like structures. These tumor-like organoids keep on growing, even if we withdraw
the growth factors they usually depend on, such as R-spondin,” Colozza notes.

What Tells Intestinal Stem Cells to Regenerate? Here’s What a New Study Says

Activating Paneth Cell Development

Upon delving deeper into this research using mouse models, Colozza and team found something unexpected.

“When Rnf43 was missing, the intestines grew tumors – as expected. But when Daam1 was missing, no tumors grew. We were puzzled by this striking difference: how
can the loss of factors in the same pathway, that behave similarly in organoids, lead to such different outcomes?”
</item 31>

<item 32>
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
</item 32>

<item 33>
Cavefish provide clues to the keto diet’s effect on autism-like behavior (Advanced Science News, 2023-11-01T08:00:00+00:00)
Ryan Lee was originally described as working at the University of Hawai‘i Mānoa. This was incorrect, and has now been corrected to say he works at Shriners
Hospital for Children Honolulu.
</item 33>

<item 34>
The people who ruined the internet (The Verge, 2023-11-01T13:00:00+00:00)
Ray reassured me that I was not crazy. Google results today do feel different from how they felt just five or six years ago for two major reasons. The first was
Google’s response to the disinformation panic around the 2016 election, which involved questioning the notion that the most reliable information could be chosen
by a form of popularity, meaning how many links a site received from other sites. As a result, the algorithm seemed to change its approach to links, especially
when it came to news and sites offering legal, financial, or health advice, and instead paid more attention to what Google came to call E-E-A-T: experience,
expertise, authoritativeness, and trustworthiness.

“E-E-A-T has had a pretty big impact on what types of results you see,” Ray told me. She’s done extensive (and fascinating) research around how certain sites
have fared under these new guidelines: Urban Dictionary, down! Mayo Clinic, up! Some people consider EEAT part of what’s making results better than ever.
</item 34>

<item 35>
Connecticut moms prowl neighborhood as zombies to raise money for breast cancer research (FOX News - Lifestyle, 2023-10-28T11:00:24+00:00)
CLICK HERE TO SIGN UP FOR OUR LIFESTYLE NEWSLETTER

"The thing about metastatic breast cancer is it seems to really take so many powerful and amazing young women," Scalera said.

"Rebecca was certainly a rock star," Scalera added. "Everything was possible with her. There were no limitations on what she could accomplish in life. She was
the perfect kind of person to convert her challenge with metastatic breast cancer into a foundation that is really focused on making a change for others."

And the Mombies, Scalera said, are focused on fun.

"It's all that Rebecca ever wanted for this foundation," Scalera said. "The Mombies are the perfect personification of that."

CLICK HERE TO GET THE FOX NEWS APP

That’s what keeps Garin and her friends dancing for donations.

"That's the most important thing to me, that we are doing this for a cause," Garin said.

"It’s not just for the kids to see us dance," she added.
</item 35>

<item 36>
Woman switched at birth spends holidays with birth mom after decades-long search: 'Feel at peace' (FOX News - Lifestyle, 2023-12-15T09:30:54+00:00)
SISTERS IN SYNC: 4 ARE PREGNANT AT THE SAME TIME WITH THEIR BABIES, IN 'COMPLETE SHOCK'

Bazella said that looking back, however, she never had a strong bond with the woman she thought was her biological mother, according to those birth records she
had found.

The woman then died in 2000.

"She was raising younger children," Bazella said of the woman she thought was her biological mother. "She had a lot going on. There just wasn’t that bond."

Still searching for a connection, Bazella decided in 2017 to see if maybe her birth father had other children.

‘Shocked and confused’

So, Bazella took a home DNA test — a technology that was newer on the market — and the results brought more confusion: She didn't match with any of her known
relatives.
</item 36>

<item 37>
Connecticut moms prowl neighborhood as zombies to raise money for breast cancer research (FOX News - Lifestyle, 2023-10-28T11:00:24+00:00)
VIRGINIA 12-YEAR-OLD IS HELPING KIDS WITH CANCER AFTER LOSING HIS OWN MOM TO THE DISEASE

"She wanted to create a unique surprise for the kids to show them we're fun and to show them that we can be exciting, too," Gavin said.

"After the first year, she said, ‘Why don't we attach a little bit of goodness to it?’ And we started ‘Dance to Donate,’ which has created this big movement.
We’ve been dancing to fund the Cancer Couch, which is an organization founded here in Fairfield."

Dr. Rebecca Timlin-Scalera created the Cancer Couch Foundation; its mission is to accelerate research and treatment — and find a cure, specifically for
metastatic breast cancer.

"The life expectancy of metastatic breast cancer [patients] is still just three to five years," her husband, Tom Scalera, told Fox News Digital.
</item 37>

<item 38>
Cavefish provide clues to the keto diet’s effect on autism-like behavior (Advanced Science News, 2023-11-01T08:00:00+00:00)
They would follow each other in groups and ceased going round in circles. There were some other behaviors, such as attention to a specific task and sleeping,
that were unaffected, but overall the results were promising and according to Yoshizawa, suggest dopamine could be key to how the diet affects behavior.

“We suspect that due to this behavior variation, probably the target of the ketogenic diet is the dopaminergic system,” he said. The challenge now is teasing
out all the complex factors that may be involved.

Diet, environment, and genes – a complex recipe

According to Yoshizawa, there are two plausible ideas as to how the ketones produced by a ketogenic diet are acting on behavior. The first involves the
mitochondria, which use either carbs or fat to produce energy in our cells, and the other involves epigenetics, which simple refers to any non-genetic influence
which turns genes on and off.

Ketones are known to create detectable increases in gene expression in cells.
</item 38>

<item 39>
What about the Mediterranean lifestyle reduces mortality? Scientists find out (Advanced Science News, 2023-09-26T09:49:27+00:00)
DOI: 10.1016/j.mayocp.2023.05.031

Feature image credit: Brooke Lark on Unsplash
</item 39>

<item 40>
Merck, Novo Nordisk, Gilead, Biogen and more: Here are the investment opportunities in global Big Pharma (Business Line, 2023-11-18T14:00:36+00:00)
Truvada is the first approved PrEP (pre-exposure prophylaxis) treatment for those at risk of viral exposure. These work at very early stage of viral exposure
and have found high success when taken regularly in the pill form.

However, treatment resistance to ARTs from prior exposure is an increasing concern in HIV patients. Gilead’s Lenacapavir, approved last year, is a single-pill
treatment regimen for patients with multi-drug resistance to ART regimen. This formulation also addresses the pill burden with a single pill.

That said, by limiting viral replication, ARTs, by design, cannot cure or lead to remission of HIV. There is hope, though. By pinpointing a cohort of patients
whose viral load was under control with limited treatment, researchers have identified broadly neutralising antibodies or bNAbs as a potential cure for HIV.
Antibodies deal with viruses but fail to do so in HIV infection.
</item 40>

<item 41>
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
</item 41>

<item 42>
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
</item 42>

<item 43>
Charlie Sheen is 'single dad' to twins, follows John Travolta, Liam Neeson raising kids solo (FOX News - Entertainment, 2023-12-17T10:00:59+00:00)
Read this article for free! Plus get unlimited access to thousands of articles, videos and more with your free account! Please enter a valid email address. By
entering your email, you are agreeing to Fox News Terms of Service and Privacy Policy , which includes our Notice of Financial Incentive . To access the
content, check your email and follow the instructions provided.

Charlie Sheen is speaking out about his current experience with fatherhood.

The actor claims that he is currently raising his two youngest children, 14-year-old twins Max and Bob, on his own. As he explained to People, most of his time
lately has been spent on "doing single dad stuff."

The boys' mother, Brooke Mueller, has struggled with drug addiction for several years. He said that recently she "has been trying to figure some stuff out on
her end, so she's not in the picture too much right now."
</item 43>

<item 44>
Early impressions of Google’s Gemini aren’t great (TechCrunch, 2023-12-07T16:12:30+00:00)
A simple question like this with a simple answer like this, and it still got it WRONG. pic.twitter.com/5GowXtscRU — Vitor de Lucca 🏳️‍🌈 /
threads.net/@vitor_dlucca (@vitor_dlucca) December 7, 2023

Note that Gemini Pro claims incorrectly that Brendan Gleeson won Best Actor last year, not Brendan Fraser — the actual winner.

I tried asking the model the same question and, bizarrely, it gave a different wrong answer:

“Navalny,” not “All the Beauty and the Bloodshed,” won Best Documentary Feature last year; “All Quiet on the Western Front” won Best International Film; “Women
Talking” won Best Adapted Screenplay; and “Pinocchio” won Best Animated Feature Film. That’s a lot of mistakes.

Science fiction author Charlie Stross found many more examples of confabulation in a recent blog post.
</item 44>

<item 45>
Suicide prevention program at Nebraska children's hospital emphasizes encouraging, 'life-saving' notes (FOX News - Health, 2023-10-18T09:30:30+00:00)
Mackenzie Parks, a licensed clinical social worker at Children's Nebraska, said the families she encountered were "touched and flattered" that the hospital
would offer follow-up support.

"The letters I’ve received in return are really telling about the impact the program has on their well-being and hope for the future," she told Fox News
Digital.

"I also feel that it helps families know that we truly do care about them when we’re assessing them — not just because it’s our job, but because we really want
them to be safe," Parks added.

TEEN GIRLS SPEND MORE TIME ON ‘SENSITIVE’ SOCIAL MEDIA CONTENT THAT CAN HARM MENTAL HEALTH, REPORT SAYS

Eva Doescher, a licensed clinical social worker in Nebraska, shared similar feedback on her past Caring Contacts experiences.

"Caring Contacts gives me a chance to slow down and learn from the powerful, short moments that I get to connect with patients and their families," she told Fox
News Digital.
</item 45>

<item 46>
Suicide prevention program at Nebraska children's hospital emphasizes encouraging, 'life-saving' notes (FOX News - Health, 2023-10-18T09:30:30+00:00)
"One hundred percent of patients enrolled in Caring Contacts are receiving follow-up," noted Schalley.

"The program normalizes the struggles and challenges of mental health and stresses the importance of ongoing treatment."

Schalley credits the success of Caring Contacts to a multitude of factors, she told Fox News Digital.

"The program normalizes the struggles and challenges of mental health and stresses the importance of ongoing treatment," she said. "It provides positive coping
skills and words of encouragement."

Plus, the program "provides the ability for the youth to maintain a positive, trusting relationship with the social worker," said Schalley.

TEEN GIRLS DEALING WITH MENTAL HEALTH CRISIS NEED ‘CONNECTION’ MOST, DOCTORS SAY

Unexpected beneficiaries of the Caring Contacts program are the staff members who write the cards.

Participating in Caring Contacts has "provided [staff] with an avenue to receive responses from the youth regarding updates on how they have progressed and hear
feedback on their experience from the initial encounter," said Schalley.
</item 46>

<item 47>
A tale of two research institutes (TechCrunch, 2023-10-01T13:51:56+00:00)
The Boston Dynamics AI Institute is still in its infancy, and therefore doesn’t have much in the way of public facing research to show just yet. It is, however,
doing a lot of hiring. This week it announced that MIT’s Kate Darling will lead research around “ethics and societal impact of robotics and AI.” From the
institute:

Darling’s team will explore immediate as well as long term questions on the implementation and use of robotics, impact on the workplace, infrastructure and
other topics. The team will perform studies and experiments designed to generate data needed for others to make informed ethics and policy decisions, and will
also develop a series of talks and workshops at the intersection of ethics, law, economics and robotics that will offer a platform for broad discussion.

“I’ve heard Gill say that making a car is taking small bits of metal and banging them up, welding them together and attaching them,” Raibert says. “That’s a
little on the primitive side. Now we have software, robotics, AI and all that stuff, and the car companies need to embrace that.
</item 47>

<item 48>
Comeback kings Richmond take the AFLW points in Cairns (The Age, 2023-10-20T23:51:34+00:00)
Dogs forward reveals battle with kidney disease Western Bulldogs forward Richelle Cranston has revealed she’s been living, and playing, with stage five chronic
kidney disease. “I still manage to do the things I love,” the inaugural AFLW player posted to Instagram. “It’s just really hard sometimes.” Richelle Cranston of
the Bulldogs: “It’s just really hard sometimes.” Credit: Getty Images The 34-year-old posted the caption along with a video detailing her life with the disease
including weekly blood tests and daily blood pressure checks, tracking water and food intake, taking medications including resonium (to lower potassium levels),
all while training in the high-performance environment.

The Dogs are Cranston’s third club after starting at Melbourne and having a stint with Geelong before heading to the Bulldogs last year. Cranston lined up for
the Bulldogs in her side’s 57-point loss to Sydney on Saturday at Whitten Oval, 14.12 (96) to 6.3 (39).
</item 48>

<item 49>
The Blueprint of Regeneration: Scientists Discover How to Turn Stem Cells’ Fate (Revyuh Media, 2023-11-24T19:00:00+00:00)
It was understood from past studies that Rnf43 could not effectively degrade Frizzled by itself, which is embedded in the cell’s plasma membrane.

“In our project, we used biochemical assays to identify which proteins interact with Rnf43.”

They discovered that the protein Daam1 is a crucial collaborator with Rnf43.

To probe the influence of Daam1 on Rnf43 and the tissue systems they influence, Colozza utilized intestinal organoids.

“We found that Daam1 is required for Rnf43 to be active, so for Rnf43 to regulate Wnt signaling at all. Further work in cells showed Rnf43 needs Daam1 to move
the Wnt receptor Frizzled into vesicles called endosomes. From the endosomes, Frizzled is shuttled to the lysosomes where it is degraded, dampening Wnt
signaling,” Colozza elaborates.

Intestinal organoids, which are three-dimensional cultures derived from adult stem cells, replicate the environment of the intestinal lining.
</item 49>

<item 50>
How is it still getting worse for Sam Bankman-Fried? (The Verge, 2023-10-12T23:08:14+00:00)
Prosecutor Danielle Sassoon had run an effective direct examination, creating an easy-to-follow narrative. By contrast, Cohen appeared to be bumbling around,
taking up one topic only to abruptly pivot. Sure, we’re still in the prosecution’s case, but Cohen had all night to prepare his lines of questioning.

Apparently, Alameda had a problem with retaining accountants

We established that Bankman-Fried had a much larger appetite for risk than Ellison. I thought perhaps it might be building to something, but this line of
questioning was quickly dropped. We established that Bankman-Fried and Ellison reacted differently to stress, and that they also had different approaches to
media: namely, that Ellison avoided it while Bankman-Fried sought it out. Okay?

We discovered that there was one accountant at Alameda in 2021, and two more junior accountants were hired in 2022. Apparently, Alameda had a problem with
retaining accountants, which didn’t surprise me much; CEOs generally don’t do the balance sheets for their companies.
</item 50>

<item 51>
Nobel Prize winner shocked by early morning phone call from Sweden: 'It was ringing during the night, but I didn’t answer it because I’m trying to get some
sleep, basically' (Fortune, 2023-10-04T21:15:43+00:00)
Rigoberto Advincula, a materials chemist at Oak Ridge National Laboratory in Tennessee, said the work helped bridge the fields of physics and chemistry, adding:
“This technology is very easy to reproduce — that’s why it became so popular and so widespread.”

Today quantum dots are commonly used in electronics displays and biomedical imaging. The florescent quality of the particles allows researchers to track how
drugs are delivered within the human body, as well as to study the precise location and growth of a tumor, for example.WERE THE WINNERS ANNOUNCED PREMATURELY?

Swedish media reported hours before Wednesday’s announcement that the Royal Swedish Academy of Sciences had sent out a news release that identified Bawendi,
Brus and Ekimov as the latest Nobel laureates.

Public broadcaster SVT said the release said they were receiving the prize for the “discovery and synthesis of quantum dots.”
</item 51>

<item 52>
Fasting could reduce signs of Alzheimer’s disease, studies suggest: ‘Profound effects’ (FOX News - Health, 2023-12-06T11:25:40+00:00)
One major limitation of the study is that it uses animal models that only represent certain aspects of disease and "do not present comorbidities or other
clinical diseases associated with aging, which are very common in Alzheimer’s patients," noted Desplats.

"Furthermore, the study was done under strictly controlled conditions that did not resemble the variety of people’s habits and environments," she added.

THE 8 BIGGEST ALZHEIMER’S DISEASE MYTHS — AND THE TRUTHS BEHIND THEM

The researchers hope that the public recognizes the importance of the circadian clock in regulating many aspects of health .

"Sustaining healthy sleep and eating habits that are more synchronized with the natural environment are vital in a society that is constantly exposed to food,
light and shift work," said Desplats.

Previous studies have supported this association between fasting and reduced Alzheimer’s risk.
</item 52>

<item 53>
Could CRISPR cure HIV someday? (Live Science: The Most Interesting Articles, 2023-11-30T21:34:30+00:00)
Related: The world's 1st CRISPR therapy has just been approved. Here's everything you need to know

HIV infects immune cells in the body. (Image credit: KATERYNA KON/SCIENCE PHOTO LIBRARY via Getty Images)

All about EBT-101

According to a recent presentation at the annual meeting of the European Society for Gene and Cell Therapy in Brussels, EBT-101 uses multiple guides to target
multiple sites in the genome and snip out large sections of latently integrated HIV DNA. This stops HIV from replicating.

Kamel Kahlili , a professor of neurovirology and gene editing at Temple University and co-founder of Excision BioTherapeutics , has been working with the
company to develop EBT-101 for a decade. In 2020 and 2023 , Khalili and his team published reports that showed that EBT-100, a precursor to EBT-101, safely
targeted and removed HIV DNA in infected primates.
</item 53>

<item 54>
The Blueprint of Regeneration: Scientists Discover How to Turn Stem Cells’ Fate (Revyuh Media, 2023-11-24T19:00:00+00:00)
Upon closer inspection of the intestinal samples, the team observed a proliferation of Paneth cells—secretory cells known for producing growth factors like Wnt
that prompt cell division—in the intestines without Rnf43. Conversely, intestines deficient in Daam1 showed no such increase in Paneth cells.

“Daam1 is required for the efficient formation of Paneth cells. When Daam1 is active, stem cells differentiate to form Paneth cells. When Daam1 is not active,
the stem cells differentiate into another cell type.”

Tumor Growth Influenced by Cellular Environment

This finding helps to explain the contrasting outcomes observed in intestines and organoids.

“In organoid culture, we scientists provide growth factors, so the knockout of both Rnf43 and Daam1 lead to tumor-like organoids. But in the intestine, there is
no little scientist providing growth factors. Instead, Paneth cells provide growth factors, like Wnt, and create the right conditions for stem cells to survive
and divide.
</item 54>

<item 55>
The people who ruined the internet (The Verge, 2023-11-01T13:00:00+00:00)
Some people consider EEAT part of what’s making results better than ever. Others see it as a form of censorship, disproportionately affecting right-wing
perspectives. Not every search query takes EEAT into account; Google has described heightened concern over sites that could impact safety, happiness, and the
ability to be an informed citizen. But the point that really hit me was that for certain kinds of information, Google had undone one of the fundamental elements
of what had made its results so appealing from the start. Now, instead of wild-west crowdsourcing, search was often reinforcing institutional authority.

You can’t just be the most powerful observer in the world for two decades and not deeply warp what you are looking at

This felt complicated at best. When it comes to health and wellness, for example, quackery is often in the eye of the beholder. Everyone knows someone who has
struggled with the limits of Western medicine. So much of the original draw of the internet was the opportunity for outlier voices to be heard alongside
established experts and elites.
</item 55>

<item 56>
The Blueprint of Regeneration: Scientists Discover How to Turn Stem Cells’ Fate (Revyuh Media, 2023-11-24T19:00:00+00:00)
“Uncontrolled stem cell proliferation may lead to tumor formation; on the other hand, if too many stem cells differentiate, the tissue will be depleted of stem
cells and ultimately unable to self-renew.”

This intricate balance is maintained through a complex network of signaling pathways and regulatory feedback loops that enable intercellular communication. A
crucial player in this process is the Wnt signaling pathway, a well-established mechanism in embryonic growth.

However, without proper regulation, an overstimulated Wnt pathway may result in abnormal cell proliferation and, consequently, tumor development.

How Is the Fate of Intestinal Stem Cells Determined?

Rnf43 is a known regulator that tempers the activity of the Wnt signaling pathway, a role initially discovered by Bon-Kyoung Koo. Previously, Rnf43 was
recognized for its ability to flag the Wnt receptor Frizzled for destruction.

“We wanted to know how Rnf43 works, and also what – in turn – controls Rnf43 and helps it to regulate Wnt signalling,” explains the research team.
</item 56>

<item 57>
‘Is this worth it?’: The difficult questions the Shameless founders have had to ask each other (The Age, 2023-10-07T18:00:00+00:00)
But these days, it’s not a moment they think of often, unless they’re asked about it in an interview. “It ended up being amazing for us that they didn’t want
the show,” says Andrews. Fast-forward to today, and the women are now well known as the “Shameless girls” – co-founders of Shameless Media, a company built out
of their passion for smart conversations about pop culture. “We feel so far removed from that time,” adds McDonald, 29, reflecting on their start. Since
launching Shameless Media – the home of not just Shameless but also the Everybody Has a Secret, Shameless Book Club and Love etc. podcasts – in 2019, the
company has gone from strength to strength. Today, it has 1.1 million followers across social media, plus 1 million unique listeners and 2½ million podcast
downloads a month. Michelle Andrews (left) wears Venroy linen knitted cross back dress, $200.
</item 57>

<item 58>
The Blueprint of Regeneration: Scientists Discover How to Turn Stem Cells’ Fate (Revyuh Media, 2023-11-24T19:00:00+00:00)
How Do Intestinal Stem Cells Know Their Destiny? What Triggers Stem Cells to Repair Our Intestines? New Research Offers Answers

What Tells Intestinal Stem Cells to Regenerate? New Study Explains

Stem cells have the remarkable ability to transform and replenish dying or injured cells. Yet, the process by which they select their cellular identity in
particular scenarios remains a puzzle.

The research team led by Bon-Kyoung Koo at IMBA, in collaboration with the Institute for Basic Science, has pinpointed a previously unknown gene, Daam1. This
gene is critical for activating the formation of secretory cells in the intestines.

This breakthrough, documented in the November 24 issue of Science Advances, heralds a new chapter in the understanding of cancer.

Much like automobiles that require constant maintenance to remain operational, our bodies rely on the continual renewal of cells to sustain organ function.
</item 58>

<item 59>
A tale of two research institutes (TechCrunch, 2023-10-01T13:51:56+00:00)
That’s at the root of the research we shared from the institute last week. Noted senior research scientist Benjamin Burchfiel:

We’ve seen some big progress with the advent of [large language models], using them to impart this high level of cognitive intelligence into robots. If you have
a robot that picks up a thing, now instead of having to specify an object, you can tell it to pick up the can of Coke. Or you can tell it to pick up the shiny
object, or you can do the same thing and do it in French. That’s really great, but if you want a robot to plug in a USB device or pick up a tissue, those models
just don’t work. They’re really useful, but they don’t solve that part of the problem. We’re focused on filling in that missing piece, and the thing we’re
really excited about now is that we actually have a system and that the fundamentals are correct.
</item 59>

<item 60>
Mysterious dog respiratory illness: What to know (Yahoo News, 2023-11-21T20:37:35+00:00)
“It’s smaller than a normal bacterium in its size and in the size of its genome. Long story short, it’s a weird bacterium that can be tough to find and
sequence.”

The germ “is new as a potential cause of disease, but it is likely to be— or to have evolved from — a component of the dog microbiome,” he said. Dogs as well as
humans have multiple types of harmless bacteria and other microorganisms living both inside and outside the body. In the gut, they are thought to aid in
digestion.

The bacterium was discovered after a painstaking search.

“After initial sequencing showed there were no known viral, bacterial or fungal pathogens, time consuming and dogged work by graduate student Lawrence Gordon
showed that 21 of the initial 30 samples from New Hampshire had some genetic material from one atypical bacterial species,” Needle said.

The UNH team is sharing its results prior to publishing a research article, hoping they will give veterinarians some information as they deal with other
respiratory syndrome outbreaks, he said.
</item 60>

<item 61>
Merck, Novo Nordisk, Gilead, Biogen and more: Here are the investment opportunities in global Big Pharma (Business Line, 2023-11-18T14:00:36+00:00)
Another route of targeting cancer cells is CAR-T therapies. From the blood drawn from the patient, T-cells are isolated and collected. Chimeric antigen
receptors (CAR), which can affect cancer cells, are then induced in these T-cells. This is done by infecting them with a nullified virus that is engineered to
generate CARs. Such cells are cultured to multiply and then reinfused into the patient’s blood stream. For instance, leukemia and lymphoma cancers have CD-19
markers, which are targeted by the CAR-T cells and then they do their job of destroying the cancer cells. This segment has also witnessed significant M&A with
Celgene acquiring Juno Therapeutics for $9 billion and Gilead acquiring Kite Pharma for $12 billion.

These novel approaches may also address the shortcomings in hematological cancers (blood) which have not faced as much success as in solid cancers.
</item 61>

<item 62>
Connecticut moms prowl neighborhood as zombies to raise money for breast cancer research (FOX News - Lifestyle, 2023-10-28T11:00:24+00:00)
BREAST CANCER SURVIVOR SAYS HER 120-POUND WEIGHT LOSS HELPED SAVE HER LIFE: 'STRONG, CONFIDENT AND HEALTHY'

Scalera said his wife was surprised to learn how few funds actually go into breast cancer research.

"I think most people we talk to are completely shocked because of all of the money that's raised by ‘pink awareness’ and other activities, which are great — not
much of that money goes into research," Scalera added.

"When Rebecca found out, she immediately was motivated. She said, ‘I'm going to take all my skills and all my ability and create this foundation.'"

Timlin-Scalera died of metastatic breast cancer in 2019.

While her mission was personal, Scalera said his wife was focused on the future.

"Rebecca was hoping that she could accelerate treatments and that she would be a beneficiary of it," Scalera said. "But she was always very, very focused on
helping others and maybe helping our children."
</item 62>

<item 63>
Connecticut moms prowl neighborhood as zombies to raise money for breast cancer research (FOX News - Lifestyle, 2023-10-28T11:00:24+00:00)
It started as this fun thing where all the kids are trick-or-treating — and then all of a sudden these moms are out there dancing."

Garin is a mom of three kids, and one of them, Victoria, 12, is a competitive dancer.

"It makes me feel proud and happy that my mom is out there dancing and raising money for a cancer cure," young Victoria Garin told Fox News Digital.

"I think that when the moms come together, they create an amazing performance that’s super fun to watch," Victoria Garin added. "After all of their hard work, I
think they deserve a 10/10."

The Mombies started out in 2016 when Terry Davis, a Fairfield mom and human resources executive, got together with a group of other moms to surprise the
neighborhood with a flash mob on Halloween.
</item 63>

<item 64>
How the conspiracy-fueled Epoch Times went mainstream and made millions (Hacker News, 2023-10-16T03:41:24+00:00)
Through the early aughts, The Epoch Times grew from an online effort to a weekly physical newspaper, with a home base in New York and a TV production company,
New Tang Dynasty Television. It raised money from followers and was staffed by unpaid volunteers. It ran aggregated articles on international issues from Voice
of America next to Thanksgiving Day explainers, dispatches from Falun Gong parades, and exposés on atrocities alleged to have been committed by the Chinese
Communist Party.

By 2019, it had gone mostly digital and was spending millions of dollars on creating a network of Facebook pages and groups and running aggressive pro-Trump ad
campaigns. The move toward explicit support of Republicans, despite Li’s teachings to stay away from U.S. politics, was foreshadowed by Li’s comments at a Falun
Gong conference a year before.

Li said that Falun Gong’s media ought to put a “constructive” spin on the news, to advance the group’s aims.
</item 64>

<item 65>
Is Sam Bankman-Fried’s defense even trying to win? (The Verge, 2023-10-04T23:02:14+00:00)
“All of that was built on lies,” Rehn said.

In his opening statement, Rehn dodged explaining cryptocurrency to the jury. Instead, he punched hard on Bankman-Fried lying and stealing.

Bankman-Fried sat almost motionless, occasionally glancing at Rehn, as the prosecutor told the jury that Bankman-Fried sold stock in FTX and borrowed millions
from lenders by lying.

The story Rehn told is familiar to anyone following the news. In May and June of 2022, Alameda Research — the crypto trading company ostensibly helmed by
Caroline Ellison — didn’t have enough to pay its bills, so it pulled customer money to repay loans. By September, the hole in the FTX balance sheet was so big
that customers could never be repaid.

FTX “didn’t have a chief risk officer, which became an issue when the storm hit.”

When CoinDesk published its article in November 2022, people realized FTX was a house of cards, Rehn said. Meanwhile, Bankman-Fried tweeted.
</item 65>

<item 66>
How the conspiracy-fueled Epoch Times went mainstream and made millions (Hacker News, 2023-10-16T03:41:24+00:00)
Most of the donors contacted by NBC News did not respond to interview requests; two declined.

The Epoch Times is pouring its revenue back into its own organization and others connected to the Falun Gong religious movement.

In the first half of this year, The Epoch Times spent 65% more on ads than in the first six months of 2022, with about half of its budget going to the X
platform, formerly Twitter, according to the market intelligence firm Sensor Tower. Other recent ad buys were made on the right-wing sites Drudge Report,
Breitbart and Rumble.

The Epoch Times paid a company called Data Managing Corporation $2.7 million for advertising services in 2021, according to tax documents. The company’s listed
address is a single-family home in New Jersey owned by a reporter for The Epoch Times, who did not return requests for comment.
</item 66>

<item 67>
How the conspiracy-fueled Epoch Times went mainstream and made millions (Hacker News, 2023-10-16T03:41:24+00:00)
Steinhauser said that a series of interviews and introductions with politicians and media figures at that year’s Conservative Political Action Conference
offered access to a wider conservative audience. The Epoch Times was a “supporting sponsor” for this year’s conference.

“They take advantage of every opportunity,” Steinhauser, who is not currently working for The Epoch Times, continued. “They studied digital marketing. They
learned how to work the system. And they did it. They're smarter than people give them credit for, and they’ve got the money to back it up.”

As a nonprofit, The Epoch Times is exempt from most federal taxes. Its mission, according to tax filings, is independent journalism, “outside of political
interests and the pursuit of profit, for the public benefit and to be truly responsible to society.”

Neither the chairman nor the editor-in-chief of The Epoch Times returned multiple requests for comment. Representatives for The Epoch Times have previously
defended it against critical reporting, labeling reports of the paper’s conservative mission, and its penchant for misinformation, “smears.”
</item 67>

<item 68>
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
</item 68>

<item 69>
Sam Bankman-Fried didn’t ask where the $8 billion went (The Verge, 2023-10-31T19:52:07+00:00)
I wouldn’t want to watch my child be vivisected, either. The jurors, however, watched the operation attentively. I suppose for most of us, $8 billion has a way
of focusing the mind.

Look, uttering phrases like “hole isn’t really the word I would use” and responding to a question by saying you wanted “a few more qualifiers and scoping on it”
do not, as a general rule, bode well for your believability. Yes, this will win certain kinds of nerd arguments. But this is a courtroom, and I have come to
believe that if you know the meaning of the word “epistemology,” you absolutely should not testify in your own defense.

“His name is Ryan Salame :p”

Bankman-Fried, like Theranos’ Elizabeth Holmes before him, got on the stand to speak directly to his state of mind in a way no other witness can.
</item 69>

<item 70>
French soccer players back African mobile video network StarNews Mobile in $3M round (TechCrunch, 2023-10-30T19:14:32+00:00)
This approach has enabled StarNews to organically expand its user base while securing nearly $8 million (including a $900,000 friends and family round, a $2
million seed investment and a $1.8 million extension) funding from an array of U.S., European and African VCs, including Investisseurs & Partenaires (I&P), Snap
via its Yellow Accelerator program, LoftyInc Capital, Graph Ventures and Expert Dojo.

The platform is structured around channels, with each creator having a dedicated channel. Kamgaing says the company works closely with creators by providing
financial support and assisting in content production; additionally, it guides the creators in their digital journey, offering support in digital acquisition.
As previously highlighted, a significant portion of the company’s user acquisition comes through telecom operators, as it’s a seamless process for, say, MTN to
send messages encouraging its customers to sign up to Star News to watch social media personalities, including music artists, comedians and influencers.
</item 70>

<item 71>
How the conspiracy-fueled Epoch Times went mainstream and made millions (Hacker News, 2023-10-16T03:41:24+00:00)
It wasn’t wrong, he said, to favorably cover a politician who shared Falun Gong’s conservative values and whose goals aligned with their own.

“If someone comes along now who can help to halt the downward spiral that the world is in, then he is truly someone extraordinary!” Li said. “He would in effect
be helping us! Wouldn’t he be helping us to save people?”

The Epoch Times also employed a tactic more often associated with fake news content farms and scammers than news organizations, creating a network of inspiring
and cute-content pages and fake accounts to inflate The Epoch Times' reach.

In 2019, following reporting by NBC News, Facebook found that The Epoch Times had “leveraged foreign actors posing as Americans to push political content” and
banned it from future advertising, citing a violation of policies, including trying to circumvent review systems.
</item 71>

<item 72>
Cavefish provide clues to the keto diet’s effect on autism-like behavior (Advanced Science News, 2023-11-01T08:00:00+00:00)
The fish avoid their peers and engage in repetitive behavior, such as swimming in circles.

“Many people first doubted that the fish have an autism-like state; I also doubted it at first,” said Yoshizawa. But as he soon found out, even patterns of gene
regulation resembled autistic patients.

Believing that cavefish might be useful for the study of autism, Yoshizawa approached his colleague Ryan Lee, a physician working with autism patients at
Shriners Hospital for Children Honolulu. “When I showed him the video of the cavefish he immediately said, ‘yes, that is very similar to what I observe in my
patients’,” recounted Yoshizawa.

Lee, who has experimented with ketogenic diets to improve autism symptoms with some success suggested they try it with the fish. In humans, not all patients
receiving the ketogenic diet improve, but some do. If it worked with the fish, they might then be able to figure out how the diet effects behavior and improve
the effectiveness of the treatment for humans.
</item 72>

<item 73>
Merck, Novo Nordisk, Gilead, Biogen and more: Here are the investment opportunities in global Big Pharma (Business Line, 2023-11-18T14:00:36+00:00)
Antibodies deal with viruses but fail to do so in HIV infection. By engineering bNAbs in a manner similar to mABs for cancer or vaccines (where antibody
reaction to neutered virus generates immune protection), HIV cure may be on the horizon.

Gilead’s several Phase-2 programmes with ART combination are in progress. Studies as recently as February 2023 presented proof of concept — 90 per cent
participants showed virological suppression at 26 weeks. Incidentally, Gilead’s Sovaldi and Harvoni were the first cures for Hepatitis C. The World Health
Organization (WHO) aims to eradicate the virus by 2030.

Alzheimer’s

The degenerative disease of the brain has proved to be a difficult challenge for pharmaceutical companies. Leqembi (lecanemab), developed by Eisai in
collaboration with Biogen, was the first and only approved drug for Alzheimer’s in July 2023.
</item 73>

<item 74>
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
</item 74>

<item 75>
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
</item 75>

<item 76>
Merck, Novo Nordisk, Gilead, Biogen and more: Here are the investment opportunities in global Big Pharma (Business Line, 2023-11-18T14:00:36+00:00)
However, with a “traditional” approval for Eisai-partnered lecanemab for Alzheimer’s (compared to accelerated approval for adacanumab), Biogen has the first
approved treatment, putting adacanumab on the backburner.

Cognitive function improvement is a critical marker for Alzheimer’s treatment and lecanemab delivers lower degeneration compared to placebo on this count. The
treatment reduced clinical decline by 27 per cent at 18 months on clinical dementia scoring and on daily living scale delivered a 37 per cent improvement
compared to placebo. As is evident, the development is satisfactory but a lot more progress is left to be made on Alzheimer’s treatment curve.

Takeaways for Investors

Analysing pharma stocks in the US rests on three factors: drugs about to expire, drugs in ramping up stage and the pipeline.
</item 76>

<item 77>
Connecticut moms prowl neighborhood as zombies to raise money for breast cancer research (FOX News - Lifestyle, 2023-10-28T11:00:24+00:00)
"But she was always very, very focused on helping others and maybe helping our children."

THIS NEW YORK MAN IS CHALLENGING YOU TO RUN 50 MILES IN 31 DAYS IN MEMORY OF HIS DAD: 'NO EXCUSES'

Timlin-Scalera was not a Mombie herself — but she loved the spirit of the effort, her husband said.

"It makes me feel proud and happy that my mom is out there dancing and raising money for a cancer cure." — Victoria Garin

"We've been very connected to the Mombies since Rebecca's diagnosis," Scalera said of his wife.

"It's such a heavy topic and it’s hard to create an event that people want to be a part of and enjoy where, at the same time, they are helping to fight a deadly
disease that impacts so many women. But putting the fun in it was always the key."
</item 77>

<item 78>
A tale of two research institutes (TechCrunch, 2023-10-01T13:51:56+00:00)
If you’re lucky, once a year you get to put together a panel built on pure kismet. Pairing Gill Pratt with Marc Raibert was exactly that for me. The two go back
several decades, to the salad days of MIT’s Leg Lab.

[A version of this story originally appeared in TechCrunch’s robotics newsletter, Actuator. Subscribe for free here.]

Raibert founded the lab at Carnegie Mellon University (CMU) in 1980, before moving operations to MIT. The team was focused on robot locomotion research that
would pave the way for Boston Dynamics’ work.

“When we first got started, all robots that had legs were very slow moving, crab-like things that would hug the ground and then tentatively take a step and hope
that things didn’t topple over and then move like a slow-moving spider,” says Raibert. “I was interested in how animals work, and I looked at that and said,
‘Wow, this is about as far from right as you can get.’
</item 78>

<item 79>
Merck, Novo Nordisk, Gilead, Biogen and more: Here are the investment opportunities in global Big Pharma (Business Line, 2023-11-18T14:00:36+00:00)
With frequent insulin injections being a primary complaint in diabetes treatment regimen, Novo Nordisk has also launched a pill version of its GLP-1RA,
Rybelsus.

HIV

From being a near-fatal prognosis, HIV is now a chronic condition with near-normal life expectancy. The first antiretroviral therapy (ART) started with
azidothymidine in the late 90s, which belongs to the nucleoside reverse transcriptase inhibitor (NRTI) class of medications. The current regimen is a
combination of NRTIs, nonnucleoside NRTIs (NNRTI), protease and integrase inhibitors and casts a heavy pill burden, apart from side effects. ART therapy is
focused on limiting viral replication at several levels of cell development. NNRTI and NRTI act at the cellular level, protease inhibitors work at the
maturation phase, integrase inhibitors at the integration phase of the viral lifecycle.
</item 79>

<item 80>
Suicide prevention program at Nebraska children's hospital emphasizes encouraging, 'life-saving' notes (FOX News - Health, 2023-10-18T09:30:30+00:00)
"I feel that it helps families know we truly do care about them when we’re assessing them – not just because it’s our job, but because we really want them to be
safe."

"Caring Contacts helps me make meaning from every interaction I have with the kids and families — that’s my ‘why,’ and what keeps me going," added Doescher.

To Schalley's knowledge, Children's Nebraska is the first pediatric emergency department to implement a program like Caring Contacts; but she hopes it will not
be the last.

"We have created a replication kit to provide other hospitals and organizations with information on how they can implement the program," she said, noting that
Children's Nebraska has presented the Caring Contacts concept at conferences and received interest from other facilities.

CLICK HERE TO SIGN UP FOR OUR HEALTH NEWSLETTER

Schalley suspects that the "intentionality" and deliberately low-tech communication between social workers and teens is another reason the program has worked so
well.
</item 80>

<item 81>
Connecticut moms prowl neighborhood as zombies to raise money for breast cancer research (FOX News - Lifestyle, 2023-10-28T11:00:24+00:00)
But putting the fun in it was always the key."

Cancer Couch is volunteer-run and privately-funded — and 100% of the money raised is matched and goes directly to fund metastatic breast cancer research at two
cutting-edge labs at the world’s leading cancer centers, Dana-Farber Cancer Institute and Memorial Sloan Kettering.

BREAST CANCER DRUG COULD HAVE POTENTIALLY SERIOUS SIDE EFFECT, NEW RESEARCH REVEALS

Scalera said Cancer Couch is a family endeavor.

His children, Bella Scalera and Luca Scalera, who now are first-year students in college and in high school, have been involved from the get-go.

"We, as a family, cover all the expenses of the foundation," Scalera said.

Since 2017, the Mombies have raised over $170,000 for Cancer Couch — and that gives Scalera hope for the cause his "intelligent, highly motivated, Division 1
athlete, psychologist" wife worked to establish.
</item 81>

<item 82>
A tale of two research institutes (TechCrunch, 2023-10-01T13:51:56+00:00)
I think the leadership at Hyundai — the chairman visited me last week, and we’re in close touch with him and the people who work with him — think that getting
into the 22nd century is an important thing to do and we’re getting started on it now.”

Pratt adds, “There’s actually this alignment that’s happening between cars and robotics, as well. Rod Brooks was the one who a few years ago said that modern
cars are eldercare robots. I think that’s really true. You think about the amount of computers in them, the amount of software that’s in them. TRI has different
divisions inside of it, one of which works on very advanced things in cars that is completely overlapping with some of the software and some of the concepts
that we’re using in the robotics space.”

For its part, the Boston Dynamics AI Institute lists three key pillars of its research: intelligence, dexterity and mobility. That’s effectively making robots
that are smarter, better at mobile manipulation and move more dynamically.
</item 82>

<item 83>
Woman switched at birth spends holidays with birth mom after decades-long search: 'Feel at peace' (FOX News - Lifestyle, 2023-12-15T09:30:54+00:00)
MICHIGAN SIBLINGS REUNITE WITH THEIR 3-YEAR-OLD BROTHER AFTER HIS 6-MONTH HOSPITAL STAY FOR CANCER TREATMENT

"I was shocked and just so confused," Bazella said. "But at the same time, I wasn’t."

"When I met my mom, I truly felt unconditional love." — Diane Bazella

Over the next four years, Bazella reached out to people who were listed on her genealogy report, trying to figure out how they could be related, but with no
success.

Finally, one woman she contacted, who showed up as a close DNA match, emailed her back.

"She reached out and said, ‘I want to figure this out with you,’" Bazella said.

It took the two women more than a year to unravel the story.

"We were thinking [that] maybe I had a different birth father … and that maybe it was one of her relatives," Bazella said.
</item 83>

<item 84>
Cavefish provide clues to the keto diet’s effect on autism-like behavior (Advanced Science News, 2023-11-01T08:00:00+00:00)
But experiments published in BMC Biology with the Mexican cavefish, Astyanax mexicanus, may help reveal the link between diet and the brain.

Cavefish, an unexpected research model

For Masato Yoshizawa, geneticist and neuroscientist at the School of Life Sciences at The University of Hawai‘i Mānoa, the cavefish is a fascinating model
system. While these fish have unique adaptions for the harsh, lightless living conditions of limestone caves in northern Mexico — such as the loss of their eyes
— they also share several basic features with vertebrates, making experimental results with these fish applicable to other species. These features include the
brain region involved in memory and emotion, as well as many genes and the signalling pathways used to control them.

Humans and other vertebrates have more complexity in these systems, and experiments with the cavefish offer a way to strip it away to investigate fundamental
questions of biology. While working with cavefish, Yoshizawa noticed similarities in their behavior and that of patients with autism.
</item 84>

<item 85>
How the conspiracy-fueled Epoch Times went mainstream and made millions (Hacker News, 2023-10-16T03:41:24+00:00)
’s most extreme right-wing stories.

There was plenty to write about: An election marred by disinformation, the bubbling culture wars and, most helpful for a media company missioned with ending the
Chinese Communist Party, a pandemic originating from China provided endless opportunities for takes that aligned with hawkish conservatives and conspiracy
theorists.

The Epoch Times was early to lay blame on China for Covid — labeling it the “CCP Virus” in its coverage. (The origin of the outbreak is unknown; the best
evidence still points to natural transmission from an animal market.) China’s documented handling of the virus, including withholding information from
researchers, a crackdown on whistleblowers and an authoritarian public health response, added credibility to The Epoch Times’ unproven claims.

“The dynamic for The Epoch Times changed in 2020, partly because of their criticism of China around Covid,” said A.J. Bauer, an assistant journalism professor
at the University of Alabama who studies conservative media.
</item 85>

<item 86>
Could CRISPR cure HIV someday? (Live Science: The Most Interesting Articles, 2023-11-30T21:34:30+00:00)
cART therapies can suppress viral replication, but if the treatment is interrupted, "the dormant proviruses can reactivate, making a cure elusive,"
Herrera-Carrillo told Live Science.

CRISPR works by targeting and cleaving specific sequences of DNA from the genome; a "guide" leads CRISPR's famous "molecular scissors" to the targeted gene.
This either deactivates the gene or allows it to be removed and swapped for different DNA. Research groups believe this strategy could be effective in removing
latent HIV infections, because it can target the viral DNA embedded in the genome, rather than only stopping replication.

Using CRISPR for HIV gene therapy has shown promise in several test-tube studies, a 2020 review in The Journal of Clinical Investigation notes. Various groups
have been working to bring the therapies from test tubes to human patients — and that brings us to EBT-101.

Related: The world's 1st CRISPR therapy has just been approved.
</item 86>

<item 87>
Charlie Sheen is 'single dad' to twins, follows John Travolta, Liam Neeson raising kids solo (FOX News - Entertainment, 2023-12-17T10:00:59+00:00)
Last year, Cain told Fox News Digital that the decision to raise his son on his own "affected my career like I can't even explain. I turned down being one of,
if not the highest-paid actor on television, for a show that ended up going six years."

CLICK HERE TO GET THE FOX NEWS APP

"The contract was very attractive," he said. "But I was in the middle of a custody dispute, so I could either be a father or take that job. It took me a split
second, not even a split second."

Having a father in a child's home is something Cain called "hugely important," and he added, "I would never change what I've done in terms of being a father
versus a career."
</item 87>

<item 88>
Connecticut moms prowl neighborhood as zombies to raise money for breast cancer research (FOX News - Lifestyle, 2023-10-28T11:00:24+00:00)
As Halloween looms up ahead, a cohort of Connecticut moms has been rehearsing their dreadful dance moves and creating creepy costumes in preparation for an
annual neighborhood performance on October 31 — all to raise money for breast cancer research.

"It’s a bonding experience," Kate Garin, 39, an accountant in Fairfield, Connecticut, told Fox News Digital.

"Many in our group are survivors," she said, "so to be able to connect with women and share stories and have someone to turn to if, God forbid, this happens to
you, it’s very touching. It’s incredible how strong these women are and how amazing they are. And we’re having a lot of fun while raising money."

TO RAISE MILLIONS FOR CANCER CHARITIES, ONE CEO WILL TREK ACROSS THE SOUTH POLE: 'A RISK WORTH TAKING'

The Mombies — a group of nurses, doctors, lawyers, accountants and more — meet in secret for several weeks before Halloween.
</item 88>

<item 89>
Merck, Novo Nordisk, Gilead, Biogen and more: Here are the investment opportunities in global Big Pharma (Business Line, 2023-11-18T14:00:36+00:00)
This comes after several failed attempts, and one controversial false start in the recent years.

Alzheimer’s disease is characterised by amyloid beta deposits on brain cells leading to shrinking and loss of cognitive abilities. Despite a clear marker of
amyloid plaques and a target area to work on, pharma companies failed to address plaque removal or a statistical improvement in cognitive functioning after
plaque removal, till the recent approval. Pfizer, Eli lilly, Merck and many others faced failure in the space. The amyloid theory itself was in question.

Biogen’s adacanumab had a peculiar start. The company itself stopped development in 2019, but it surprisingly pursued a high-dose study into 2021. Later, FDA
approved adacanumab with an accelerated approval for high-dose version, which faced sharp criticism. Three advisers resigned over the approval of the drug that
could have cost $56,000 per annum to administer.
</item 89>

<item 90>
Connecticut moms prowl neighborhood as zombies to raise money for breast cancer research (FOX News - Lifestyle, 2023-10-28T11:00:24+00:00)
"Nobody does makeup on their own."

OHIO WOMAN, THE FIRST PERSON TO RECEIVE A BREAST CANCER VACCINE IN TRIAL, AWAITS RESULTS: 'VERY EXCITED'

They’ve also learned some solid hacks for looking more like the undead.

"We work together and we all have our own little tips and tricks on how to ‘dirty’ our costumes and

make them look raggedy," Garin said.

"Funny enough, coffee grinds is one thing that works well as dirt. So I've been having my husband empty all the coffee grinds into a bowl, and then I add a
little bit of water, and then you just kind of rub it on the costume."

But it’s all kept very hush-hush.

RUNNING ACROSS AMERICA TO FIGHT CANCER: UK MAN RUNS 50 MILES PER DAY FROM LA TO NYC IN MOM’S MEMORY

"Now it's almost like a mysterious thing," Garin said. "People wonder, ‘Oh, are you a Mombie?
</item 90>

<item 91>
Connecticut moms prowl neighborhood as zombies to raise money for breast cancer research (FOX News - Lifestyle, 2023-10-28T11:00:24+00:00)
"It’s not just for the kids to see us dance," she added. "It's amazing that we can have fun with it, but the main idea is that this is very dear to our hearts."

To donate to this year's project, visit www.mombies.org.
</item 91>

<item 92>
Merck, Novo Nordisk, Gilead, Biogen and more: Here are the investment opportunities in global Big Pharma (Business Line, 2023-11-18T14:00:36+00:00)
Keytruda and Opdivo (from Bristol-Myers Squibb) that target PD-1 and Tecentriq (a PD-L1 inhibitor by Roche) can stop T-cells from switching off — by blocking
the PD-1/PD-L1 interaction between a cancer cell and a T-cell. This allows for normal immune action on cancer cells.

However, mABs have not had a high success rate. Treatment-resistant patient cohorts to mABs stood considerably high at 70-80 per cent.

Combining the chemo route of toxicity and mABs’ targeted actions on cancer cells are Antibody Drug Conjugates or ADCs. These rely on an mAB to target cancer
cells and then release the cytotoxin into the cancer cells. The link to join the mAB and the toxin makes ADCs a three-part drug.
</item 92>

<item 93>
The Blueprint of Regeneration: Scientists Discover How to Turn Stem Cells’ Fate (Revyuh Media, 2023-11-24T19:00:00+00:00)
When Paneth cells are lacking – such as when Daam1 is not active to drive cells into becoming Paneth cells – stem cells will not divide much. But when there are
too many Paneth cells – such as in intestines lacking Rnf43 – the excessive growth factors can contribute to the formation of tumors.”

The findings from Colozza and his team mark the first genetic evidence that Daam1, associated with the non-canonical Wnt pathway, plays a critical role in
designating Paneth cell fate and the evolution of this key secretory cell type.

“We show that tumor cells modify their microenvironment, and influence their supporting environment so that they can grow better.”

Image Credit: iStock
</item 93>

<item 94>
Merck, Novo Nordisk, Gilead, Biogen and more: Here are the investment opportunities in global Big Pharma (Business Line, 2023-11-18T14:00:36+00:00)
Oncology

From plain chemotherapy, to surgery, to radiation and now immunotherapy, cancer treatment has come a long way. Immunotherapy, as the name suggests, is a
pharmaceutical way of using the body’s immune system to eradicate cancer cells.

Pembrolizumab (Keytruda) approved in 2014 is the first major Monoclonal anti body or mAB from Merck. The product has raked in approvals for several cancers and
has generated $20 billion in sales in 2022. This works by helping T-cells find and attack cancer cells. The PD-1 protein on T-cells is deactivated by PD-L1
protein found on the surface of a cancerous cell.
</item 94>

<item 95>
A tale of two research institutes (TechCrunch, 2023-10-01T13:51:56+00:00)
I went the other way to see if we can do something where the dynamics and the energy in the machine [were] part of the story, and springs and bouncing were part
of the story. My lab worked on that. We built pogo stick robots.”

Raibert ran the lab for 15 years. A number of future robotics luminaries would make their way through the program over the course of its existence, including AI
ethics professor Joanna Bryson, research scientist Jerry Pratt, Wobbleworks co-founder Peter Dilworth, artist Daniel Paluska, CSAIL professor/Toyota Research
Institute (TRI) VP Russ Tedrake, UC Berkeley professor Ken Goldberg, Boston Dynamics CEO Rob Playter and Agility Robotics co-founder Jonathan Hurst, who was a
visiting student from CMU one summer.

Raibert and Pratt first crossed paths when the latter was a student at MIT. Raibert would found Boston Dynamics in 1992, handing the Leg Lab keys over to Pratt
three years later.

“Marc was an incredibly generous professor,” Pratt says of their early days.
</item 95>

<item 96>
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
</item 96>

<item 97>
Mayo Clinic sees AI as 'transformative force' in health care, appoints Dr. Bhavik Patel as chief AI officer (FOX News - Health, 2023-10-10T09:30:18+00:00)
Key benefits of AI in health care

Patel said he views AI as a "powerful instrument" that helps magnify physicians’ capabilities rather than replacing them.

"One of AI's primary strengths is its ability to recognize patterns that might escape the human eye," he said.

"Whether it's intricate anomalies in medical imaging or subtle patterns in patient histories, AI can pinpoint details that make a significant difference in
diagnosis and treatment."

The technology also helps providers by sifting through and analyzing vast volumes of information, far more than what would be humanly possible, Patel said.

It also automates mundane and routine tasks, allowing health care professionals to redirect their focus to the patient, he noted.

AI TECH AIMS TO HELP PATIENTS CATCH DISEASE EARLY, EVEN ‘REVERSE THEIR BIOLOGICAL AGE’

Early risk detection is another key benefit.

"AI tools can predict potential health risks by analyzing a combination of genetic, behavioral and environmental factors, facilitating early interventions and
potentially saving lives," Patel said.
</item 97>

<item 98>
The best shows to stream in December (The Sydney Morning Herald, 2023-11-30T22:00:00+00:00)
With stories in The Age and Sydney Morning Herald, as well as on 60 Minutes, journalists Nick McKenzie and Chris Masters pushed to bring the truth to the
public, navigating divisions in the SAS and eventually the defamation trial that Roberts-Smith brought to court and lost. It’s been a compelling saga, and Dora
Weekley’s documentary should include hitherto unknown details and unheard commentary.

Advertisement

I still haven’t got over the nightmarish sounds of a spinal surgery going very wrong in the first season, but nonetheless Dr Death (December 22) is back for a
second serve of malpractice and monstrous medical egos. This American true crime drama is now an anthology. Every season is a different doctor whose abuse of
privilege posed a criminal risk to their patients. The new season will cover Paolo Macchiarini, an Italian surgeon and researcher who was accused of laboratory
fraud and manipulative behaviour.
</item 98>

<item 99>
In the end, the FTX trial was about the friends screwed along the way (The Verge, 2023-10-26T12:00:00+00:00)
A substantial chunk had been spent on various investments, including in the celebrity-connected venture firm K5, trading firm Modulo (co-founded by one of
Bankman-Fried’s ex-girlfriends), and AI company Anthropic.

Another $413 million had gone directly to Bankman-Fried himself, through his wholly-owned company Paper Bird. “Outflows to insiders,” which suggested Singh’s
not-quite-loans were included, was $192 million; real estate was another $228 million; and the donations to Gabe Bankman-Fried’s Guarding Against Pandemics,
combined with the philanthropy from the FTX Foundation, totaled less than $40 million.

It is easy to lie with words and harder to lie with money.
</item 99>

<item 100>
Founders, are events useful? (TechCrunch, 2023-10-13T19:05:37+00:00)
The article is well worth a read, to figure out in which circumstances you can expect a decent return on investment on your event-going antics.

Today’s newsletter is going to be a bit more to the point than usual: I’m laid up at home with pneumonia (yes, I really am an 86-year-old grandmother.
Surprise!), so forgive the antibiotics-addled ramblings this week. I hope I’ll be back with non-pharmaceutically-enhanced ramblings next week.

Artificial intelligence: Y’all just can’t get enough

Our most-read stories consistently continue to be about AI. No big surprise, perhaps, the AI hype cycle continues apace. This week there’s been a bunch of
stories about the seedy underbelly of AI, including how humans are part of the problem, continuing to trick AI systems into generating boobs and 9/11 memes. Oh,
humans. We spoke with investors to figure out whether the future of AI has hope for us beyond daft memes. (Spoiler alert: Yes.)
</item 100>
=== END ITEM id=28100f6a88321b88 ===
