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

=== ITEM id=f11e4b92de64062d ===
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
The new, ‘efficient’ Spotify has a very different approach to podcasting (The Verge, 2023-10-25T16:10:29+00:00)
Wondery, which is owned by Amazon, will make many of its podcasts available on three new channels on Freevee, an ad-supported video streaming service also owned
by Amazon that was formerly known as IMDb TV (yes, Amazon owns IMDb, too).

On October 31st, Freevee will launch three dedicated Wondery channels: a flagship channel focused on entertainment programming like Baby, This is Keke Palmer,
Business Wars, and American Scandal; Exhibit C, which will feature true crime shows like This is Actually Happening, Dr. Death, and Morbid; Wondery; and Wondery
Sports, with shows including Don’t Call It a Comeback and Gladiator. The visuals will be a mix of on-camera recordings, animations, and show art — but I
wouldn’t bank on that being the main draw.

It’s an interesting strategy for discovery, though I am not sure how replicable it is beyond Amazon.
</item 1>

<item 2>
Connecticut moms prowl neighborhood as zombies to raise money for breast cancer research (FOX News - Lifestyle, 2023-10-28T11:00:24+00:00)
VIRGINIA 12-YEAR-OLD IS HELPING KIDS WITH CANCER AFTER LOSING HIS OWN MOM TO THE DISEASE

"She wanted to create a unique surprise for the kids to show them we're fun and to show them that we can be exciting, too," Gavin said.

"After the first year, she said, ‘Why don't we attach a little bit of goodness to it?’ And we started ‘Dance to Donate,’ which has created this big movement.
We’ve been dancing to fund the Cancer Couch, which is an organization founded here in Fairfield."

Dr. Rebecca Timlin-Scalera created the Cancer Couch Foundation; its mission is to accelerate research and treatment — and find a cure, specifically for
metastatic breast cancer.

"The life expectancy of metastatic breast cancer [patients] is still just three to five years," her husband, Tom Scalera, told Fox News Digital.
</item 2>

<item 3>
Merck, Novo Nordisk, Gilead, Biogen and more: Here are the investment opportunities in global Big Pharma (Business Line, 2023-11-18T14:00:36+00:00)
This comes after several failed attempts, and one controversial false start in the recent years.

Alzheimer’s disease is characterised by amyloid beta deposits on brain cells leading to shrinking and loss of cognitive abilities. Despite a clear marker of
amyloid plaques and a target area to work on, pharma companies failed to address plaque removal or a statistical improvement in cognitive functioning after
plaque removal, till the recent approval. Pfizer, Eli lilly, Merck and many others faced failure in the space. The amyloid theory itself was in question.

Biogen’s adacanumab had a peculiar start. The company itself stopped development in 2019, but it surprisingly pursued a high-dose study into 2021. Later, FDA
approved adacanumab with an accelerated approval for high-dose version, which faced sharp criticism. Three advisers resigned over the approval of the drug that
could have cost $56,000 per annum to administer.
</item 3>

<item 4>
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
</item 4>

<item 5>
The best shows to stream in December (The Sydney Morning Herald, 2023-11-30T22:00:00+00:00)
With stories in The Age and Sydney Morning Herald, as well as on 60 Minutes, journalists Nick McKenzie and Chris Masters pushed to bring the truth to the
public, navigating divisions in the SAS and eventually the defamation trial that Roberts-Smith brought to court and lost. It’s been a compelling saga, and Dora
Weekley’s documentary should include hitherto unknown details and unheard commentary.

Advertisement

I still haven’t got over the nightmarish sounds of a spinal surgery going very wrong in the first season, but nonetheless Dr Death (December 22) is back for a
second serve of malpractice and monstrous medical egos. This American true crime drama is now an anthology. Every season is a different doctor whose abuse of
privilege posed a criminal risk to their patients. The new season will cover Paolo Macchiarini, an Italian surgeon and researcher who was accused of laboratory
fraud and manipulative behaviour.
</item 5>

<item 6>
Merck, Novo Nordisk, Gilead, Biogen and more: Here are the investment opportunities in global Big Pharma (Business Line, 2023-11-18T14:00:36+00:00)
Oncology

From plain chemotherapy, to surgery, to radiation and now immunotherapy, cancer treatment has come a long way. Immunotherapy, as the name suggests, is a
pharmaceutical way of using the body’s immune system to eradicate cancer cells.

Pembrolizumab (Keytruda) approved in 2014 is the first major Monoclonal anti body or mAB from Merck. The product has raked in approvals for several cancers and
has generated $20 billion in sales in 2022. This works by helping T-cells find and attack cancer cells. The PD-1 protein on T-cells is deactivated by PD-L1
protein found on the surface of a cancerous cell.
</item 6>

<item 7>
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
</item 7>

<item 8>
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
</item 8>

<item 9>
How the conspiracy-fueled Epoch Times went mainstream and made millions (Hacker News, 2023-10-16T03:41:24+00:00)
It wasn’t wrong, he said, to favorably cover a politician who shared Falun Gong’s conservative values and whose goals aligned with their own.

“If someone comes along now who can help to halt the downward spiral that the world is in, then he is truly someone extraordinary!” Li said. “He would in effect
be helping us! Wouldn’t he be helping us to save people?”

The Epoch Times also employed a tactic more often associated with fake news content farms and scammers than news organizations, creating a network of inspiring
and cute-content pages and fake accounts to inflate The Epoch Times' reach.

In 2019, following reporting by NBC News, Facebook found that The Epoch Times had “leveraged foreign actors posing as Americans to push political content” and
banned it from future advertising, citing a violation of policies, including trying to circumvent review systems.
</item 9>

<item 10>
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
</item 10>

<item 11>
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
</item 11>

<item 12>
Mayo Clinic sees AI as 'transformative force' in health care, appoints Dr. Bhavik Patel as chief AI officer (FOX News - Health, 2023-10-10T09:30:18+00:00)
AS AI SHOWS UP IN DOCTORS' OFFICES, MOST PATIENTS ARE GIVING PERMISSION AS EXPERTS ADVISE CAUTION

"This model uses data from chest CT exams — often conducted for unrelated health issues, such as COVID or lung nodules — and identifies future heart disease
risk, which unfortunately even expert physicians can't discern from the scan," he said.

"The model helps cardiologists prevent potential heart attacks rather than treating them reactively."

Mayo Clinic has also developed AI models that predict the prognosis of patients with diseases such as colon cancer , detect risks of future cancers using
existing medical records, and predict 30-day hospital readmission or hospital-acquired infections, Patel said.

"AI can pinpoint details that make a significant difference in diagnosis and treatment."

"Our focus is not only to develop these AI models, but to ensure that the benefits of these models reach patients swiftly," he added.
</item 12>

<item 13>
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
</item 13>

<item 14>
Connecticut moms prowl neighborhood as zombies to raise money for breast cancer research (FOX News - Lifestyle, 2023-10-28T11:00:24+00:00)
They select a theme and music, a mashup that always includes Michael Jackson’s "Thriller." They also work with professional choreographers and finetune their
costumes.

"There's a lot of planning that goes into place and there's a lot of commitment and hard work, but it pays off," Garin said.

CALIFORNIA WOMAN WITH STAGE 4 BREAST CANCER DENIED MAMMOGRAM AT AGE 29: 'I'LL BE FIGHTING FOREVER'

"We're all working moms and we all have kids and lacrosse tournaments and baseball tournaments. And so, you know, we try to weave it all in," she added.

Costume design and make up are a big part of the experience.

"We have a couple of Mombies who are very talented in the makeup world," Garin said.

"Before the show, we'll get together in groups and help each other," she added. "Nobody does makeup on their own."
</item 14>

<item 15>
How the conspiracy-fueled Epoch Times went mainstream and made millions (Hacker News, 2023-10-16T03:41:24+00:00)
With the new bedfellows came a new revenue stream. Though Falun Gong practitioners had been a reliable source of small donations in previous years, in 2020 the
group started to receive gifts and grants from big money conservative donors.

While The Epoch Times is not required to list its donors, it reported $8.4 million in revenue from contributions and grants in 2020 and 2021. Tax documents from
that period filed by scores of donors, accessed through ProPublica’s nonprofit explorer, show some of those funds came from conservative donors and foundations.

In 2021, The Epoch Times received $55,750 from the National Christian Charitable Foundation, which connects anonymous donors with Christian causes, and $31,000
from Donors Trust, a fund for conservative and libertarian donors. Smaller donations came from individuals — real estate agents, investors and surgeons among
them — and small family foundations, most of which support right-wing causes, including evangelical Christian groups, anti-vaccine groups and far-right media
organizations.
</item 15>

<item 16>
Connecticut moms prowl neighborhood as zombies to raise money for breast cancer research (FOX News - Lifestyle, 2023-10-28T11:00:24+00:00)
"People wonder, ‘Oh, are you a Mombie? Are you guys dancing?’ It's fun. Even my own kids don't know what songs we’re dancing to each year. I think the mystery
of it gets people enticed."

"Putting the fun in it was always the key." — Tom Scalera

On Halloween night, the Fairfield Beach neighborhood comes alive as housewives, movie stars, socialites, prisoners, school girls, cheerleaders, soldiers and
cooks — all turned to zombies — emerge from ordinary homes and put on a spectacular show.

"We dance four or five times that night or as many times as people show up," Garin said.

BREAST CANCER BREAKTHROUGH: AI PREDICTS A THIRD OF CASES PRIOR TO DIAGNOSIS IN MAMMOGRAPHY STUDY

"They start sitting on the lawn of the people across the street.
</item 16>

<item 17>
Mayo Clinic sees AI as 'transformative force' in health care, appoints Dr. Bhavik Patel as chief AI officer (FOX News - Health, 2023-10-10T09:30:18+00:00)
ARTIFICIAL INTELLIGENCE HELPS DOCTORS PREDICT PATIENTS’ RISK OF DYING, STUDY FINDS: ‘SENSE OF URGENCY’

It’s important to protect data privacy and security as well, Patel noted, due to the large amounts of information that must be fed to AI models.

While AI's capabilities are "immense and ever-growing," Patel emphasized that AI’s role is to be an ally.

CLICK HERE TO SIGN UP FOR OUR HEALTH NEWSLETTER

"Humans caring for humans is the bedrock of health care — AI strengthens that foundation, but doesn’t replace it," he said.

"AI can offer insights and assist in decision-making, but human touch, intuition and empathy cannot be replicated by algorithms."

CLICK HERE TO GET THE FOX NEWS APP

While AI promises a "new frontier" in health care — Patel calls for a balance of "enthusiasm and caution."
</item 17>

<item 18>
What about the Mediterranean lifestyle reduces mortality? Scientists find out (Advanced Science News, 2023-09-26T09:49:27+00:00)
DOI: 10.1016/j.mayocp.2023.05.031

Feature image credit: Brooke Lark on Unsplash
</item 18>

<item 19>
Cavefish provide clues to the keto diet’s effect on autism-like behavior (Advanced Science News, 2023-11-01T08:00:00+00:00)
Ryan Lee was originally described as working at the University of Hawai‘i Mānoa. This was incorrect, and has now been corrected to say he works at Shriners
Hospital for Children Honolulu.
</item 19>

<item 20>
The Blueprint of Regeneration: Scientists Discover How to Turn Stem Cells’ Fate (Revyuh Media, 2023-11-24T19:00:00+00:00)
It was understood from past studies that Rnf43 could not effectively degrade Frizzled by itself, which is embedded in the cell’s plasma membrane.

“In our project, we used biochemical assays to identify which proteins interact with Rnf43.”

They discovered that the protein Daam1 is a crucial collaborator with Rnf43.

To probe the influence of Daam1 on Rnf43 and the tissue systems they influence, Colozza utilized intestinal organoids.

“We found that Daam1 is required for Rnf43 to be active, so for Rnf43 to regulate Wnt signaling at all. Further work in cells showed Rnf43 needs Daam1 to move
the Wnt receptor Frizzled into vesicles called endosomes. From the endosomes, Frizzled is shuttled to the lysosomes where it is degraded, dampening Wnt
signaling,” Colozza elaborates.

Intestinal organoids, which are three-dimensional cultures derived from adult stem cells, replicate the environment of the intestinal lining.
</item 20>

<item 21>
Sam Altman backs teens’ startup, Google unveils the Pixel 8 and TikTok tests an ad-free tier (TechCrunch, 2023-10-07T20:15:26+00:00)
On Equity this week, the crew talked about the SBF trial; deals from VR firms Rainforest, At One Ventures, Section 32 and Greylock, where venture funding has
declined; and how Fearless Fund, a firm founded to invest in women of color, is being barred from awarding grants to Black women founders.

Meanwhile, Found featured Esther Rodriguez-Villegas from Acurable, a medical device company that makes patient-friendly wearable devices to diagnose and manage
respiratory conditions at home. As a career-long academic, Rodriguez-Villegas talks about how she never intended to be a founder until she learned about how the
currently available medical devices make it extremely difficult to detect and treat diseases like sleep apnea and epilepsy.

And over on Chain Reaction, Jacquelyn did a crossover episode with Alex about the SBF trial.
</item 21>

<item 22>
Ozempic, Wegovy may be linked to stomach paralysis and other digestive issues in large-scale study (FOX News - Health, 2023-10-07T09:30:42+00:00)
"Novo Nordisk stands behind the safety and efficacy of all of our GLP-1RA medicines when used consistent with the product labeling and approved indications."

CLICK HERE TO GET THE FOX NEWS APP

Novo Nordisk continued, "With respect to the study, as the authors acknowledge, the study has limitations, including potential confounding by indication and by
other factors."

The company added, "It is also important to note that the study analyzed data collected during the period between 2006 and 2020. During this time, Wegovy was
not on the market; Saxenda was first approved in December 2014. In addition, Victoza was FDA-approved in January 2010 and Ozempic was FDA-approved in December
2017."

Daniella Genovese of Fox News Digital contributed to this report.
</item 22>

<item 23>
Connecticut moms prowl neighborhood as zombies to raise money for breast cancer research (FOX News - Lifestyle, 2023-10-28T11:00:24+00:00)
"It’s not just for the kids to see us dance," she added. "It's amazing that we can have fun with it, but the main idea is that this is very dear to our hearts."

To donate to this year's project, visit www.mombies.org.
</item 23>

<item 24>
How the conspiracy-fueled Epoch Times went mainstream and made millions (Hacker News, 2023-10-16T03:41:24+00:00)
Epoch Times representatives also deny an affiliation with Falun Gong, despite the two groups’ clear financial and organizational ties: The Epoch Times board
members and most staff are Falun Gong practitioners. The nonprofits behind The Epoch Times and Friends of Falun Gong, the movement’s advocacy organization,
share executives and provide grants and services to each other, according to tax filings. And the newspaper, along with a digital production company and the
heavily advertised dance troupe Shen Yun, make up a nonprofit network that the leader of the religious movement calls “our media.”

Li Hongzhi during an interview in New York in 1999. Henny Ray Abrams / AFP via Getty Images

In 2009, Li Hongzhi came to speak to his followers, volunteers who worked at The Epoch Times’ offices in Manhattan. Li’s instructions for the group were simple.
They needed to reach people outside of the Falun Gong religious community. And they needed to make money. A lot of it.
</item 24>

<item 25>
Cavefish provide clues to the keto diet’s effect on autism-like behavior (Advanced Science News, 2023-11-01T08:00:00+00:00)
But experiments published in BMC Biology with the Mexican cavefish, Astyanax mexicanus, may help reveal the link between diet and the brain.

Cavefish, an unexpected research model

For Masato Yoshizawa, geneticist and neuroscientist at the School of Life Sciences at The University of Hawai‘i Mānoa, the cavefish is a fascinating model
system. While these fish have unique adaptions for the harsh, lightless living conditions of limestone caves in northern Mexico — such as the loss of their eyes
— they also share several basic features with vertebrates, making experimental results with these fish applicable to other species. These features include the
brain region involved in memory and emotion, as well as many genes and the signalling pathways used to control them.

Humans and other vertebrates have more complexity in these systems, and experiments with the cavefish offer a way to strip it away to investigate fundamental
questions of biology. While working with cavefish, Yoshizawa noticed similarities in their behavior and that of patients with autism.
</item 25>

<item 26>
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
</item 26>

<item 27>
EU commissioner sidesteps MEPs’ questions about CSAM microtargeting (TechCrunch, 2023-10-25T21:02:44+00:00)
In a blog post ahead of today’s hearing — which deploys a crisis-PR-esque headline claim of “setting the record straight” — she criticized the article as “a
series of insinuations looking for a home”; claiming it paired an outline of “a selection of meetings I had, of events I attended, or conferences I addressed”
with “a conspiratorial tone” in an attempt “to create the impression of financial influence where there is none”.

Fotiadis was asked by the LIBE committee about the accusation that the journalists had, essentially, been spreading disinformation — and specifically whether he
believed Johansson and the Commission’s response to it amounted to a restriction on media freedom. He responded by saying he did not think that was the case.
But went on to express surprise at how the Commission had reacted to the scrutiny — to its instinct to deploy “spin-doctor” tactics to try to discredit the
article, rather than engaging with the substance of the concerns being raised.
</item 27>

<item 28>
Merck, Novo Nordisk, Gilead, Biogen and more: Here are the investment opportunities in global Big Pharma (Business Line, 2023-11-18T14:00:36+00:00)
Keytruda and Opdivo (from Bristol-Myers Squibb) that target PD-1 and Tecentriq (a PD-L1 inhibitor by Roche) can stop T-cells from switching off — by blocking
the PD-1/PD-L1 interaction between a cancer cell and a T-cell. This allows for normal immune action on cancer cells.

However, mABs have not had a high success rate. Treatment-resistant patient cohorts to mABs stood considerably high at 70-80 per cent.

Combining the chemo route of toxicity and mABs’ targeted actions on cancer cells are Antibody Drug Conjugates or ADCs. These rely on an mAB to target cancer
cells and then release the cytotoxin into the cancer cells. The link to join the mAB and the toxin makes ADCs a three-part drug.
</item 28>

<item 29>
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
</item 29>

<item 30>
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
</item 30>

<item 31>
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
</item 31>

<item 32>
Nobel Prize winner shocked by early morning phone call from Sweden: 'It was ringing during the night, but I didn’t answer it because I’m trying to get some
sleep, basically' (Fortune, 2023-10-04T21:15:43+00:00)
Rigoberto Advincula, a materials chemist at Oak Ridge National Laboratory in Tennessee, said the work helped bridge the fields of physics and chemistry, adding:
“This technology is very easy to reproduce — that’s why it became so popular and so widespread.”

Today quantum dots are commonly used in electronics displays and biomedical imaging. The florescent quality of the particles allows researchers to track how
drugs are delivered within the human body, as well as to study the precise location and growth of a tumor, for example.WERE THE WINNERS ANNOUNCED PREMATURELY?

Swedish media reported hours before Wednesday’s announcement that the Royal Swedish Academy of Sciences had sent out a news release that identified Bawendi,
Brus and Ekimov as the latest Nobel laureates.

Public broadcaster SVT said the release said they were receiving the prize for the “discovery and synthesis of quantum dots.”
</item 32>

<item 33>
Merck, Novo Nordisk, Gilead, Biogen and more: Here are the investment opportunities in global Big Pharma (Business Line, 2023-11-18T14:00:36+00:00)
Another route of targeting cancer cells is CAR-T therapies. From the blood drawn from the patient, T-cells are isolated and collected. Chimeric antigen
receptors (CAR), which can affect cancer cells, are then induced in these T-cells. This is done by infecting them with a nullified virus that is engineered to
generate CARs. Such cells are cultured to multiply and then reinfused into the patient’s blood stream. For instance, leukemia and lymphoma cancers have CD-19
markers, which are targeted by the CAR-T cells and then they do their job of destroying the cancer cells. This segment has also witnessed significant M&A with
Celgene acquiring Juno Therapeutics for $9 billion and Gilead acquiring Kite Pharma for $12 billion.

These novel approaches may also address the shortcomings in hematological cancers (blood) which have not faced as much success as in solid cancers.
</item 33>

<item 34>
The Blueprint of Regeneration: Scientists Discover How to Turn Stem Cells’ Fate (Revyuh Media, 2023-11-24T19:00:00+00:00)
When Paneth cells are lacking – such as when Daam1 is not active to drive cells into becoming Paneth cells – stem cells will not divide much. But when there are
too many Paneth cells – such as in intestines lacking Rnf43 – the excessive growth factors can contribute to the formation of tumors.”

The findings from Colozza and his team mark the first genetic evidence that Daam1, associated with the non-canonical Wnt pathway, plays a critical role in
designating Paneth cell fate and the evolution of this key secretory cell type.

“We show that tumor cells modify their microenvironment, and influence their supporting environment so that they can grow better.”

Image Credit: iStock
</item 34>

<item 35>
A tale of two research institutes (TechCrunch, 2023-10-01T13:51:56+00:00)
That’s at the root of the research we shared from the institute last week. Noted senior research scientist Benjamin Burchfiel:

We’ve seen some big progress with the advent of [large language models], using them to impart this high level of cognitive intelligence into robots. If you have
a robot that picks up a thing, now instead of having to specify an object, you can tell it to pick up the can of Coke. Or you can tell it to pick up the shiny
object, or you can do the same thing and do it in French. That’s really great, but if you want a robot to plug in a USB device or pick up a tissue, those models
just don’t work. They’re really useful, but they don’t solve that part of the problem. We’re focused on filling in that missing piece, and the thing we’re
really excited about now is that we actually have a system and that the fundamentals are correct.
</item 35>

<item 36>
Connecticut moms prowl neighborhood as zombies to raise money for breast cancer research (FOX News - Lifestyle, 2023-10-28T11:00:24+00:00)
As Halloween looms up ahead, a cohort of Connecticut moms has been rehearsing their dreadful dance moves and creating creepy costumes in preparation for an
annual neighborhood performance on October 31 — all to raise money for breast cancer research.

"It’s a bonding experience," Kate Garin, 39, an accountant in Fairfield, Connecticut, told Fox News Digital.

"Many in our group are survivors," she said, "so to be able to connect with women and share stories and have someone to turn to if, God forbid, this happens to
you, it’s very touching. It’s incredible how strong these women are and how amazing they are. And we’re having a lot of fun while raising money."

TO RAISE MILLIONS FOR CANCER CHARITIES, ONE CEO WILL TREK ACROSS THE SOUTH POLE: 'A RISK WORTH TAKING'

The Mombies — a group of nurses, doctors, lawyers, accountants and more — meet in secret for several weeks before Halloween.
</item 36>

<item 37>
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
</item 37>

<item 38>
Connecticut moms prowl neighborhood as zombies to raise money for breast cancer research (FOX News - Lifestyle, 2023-10-28T11:00:24+00:00)
"But she was always very, very focused on helping others and maybe helping our children."

THIS NEW YORK MAN IS CHALLENGING YOU TO RUN 50 MILES IN 31 DAYS IN MEMORY OF HIS DAD: 'NO EXCUSES'

Timlin-Scalera was not a Mombie herself — but she loved the spirit of the effort, her husband said.

"It makes me feel proud and happy that my mom is out there dancing and raising money for a cancer cure." — Victoria Garin

"We've been very connected to the Mombies since Rebecca's diagnosis," Scalera said of his wife.

"It's such a heavy topic and it’s hard to create an event that people want to be a part of and enjoy where, at the same time, they are helping to fight a deadly
disease that impacts so many women. But putting the fun in it was always the key."
</item 38>

<item 39>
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
</item 39>

<item 40>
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
</item 40>

<item 41>
Connecticut moms prowl neighborhood as zombies to raise money for breast cancer research (FOX News - Lifestyle, 2023-10-28T11:00:24+00:00)
It started as this fun thing where all the kids are trick-or-treating — and then all of a sudden these moms are out there dancing."

Garin is a mom of three kids, and one of them, Victoria, 12, is a competitive dancer.

"It makes me feel proud and happy that my mom is out there dancing and raising money for a cancer cure," young Victoria Garin told Fox News Digital.

"I think that when the moms come together, they create an amazing performance that’s super fun to watch," Victoria Garin added. "After all of their hard work, I
think they deserve a 10/10."

The Mombies started out in 2016 when Terry Davis, a Fairfield mom and human resources executive, got together with a group of other moms to surprise the
neighborhood with a flash mob on Halloween.
</item 41>

<item 42>
Founders, are events useful? (TechCrunch, 2023-10-13T19:05:37+00:00)
The article is well worth a read, to figure out in which circumstances you can expect a decent return on investment on your event-going antics.

Today’s newsletter is going to be a bit more to the point than usual: I’m laid up at home with pneumonia (yes, I really am an 86-year-old grandmother.
Surprise!), so forgive the antibiotics-addled ramblings this week. I hope I’ll be back with non-pharmaceutically-enhanced ramblings next week.

Artificial intelligence: Y’all just can’t get enough

Our most-read stories consistently continue to be about AI. No big surprise, perhaps, the AI hype cycle continues apace. This week there’s been a bunch of
stories about the seedy underbelly of AI, including how humans are part of the problem, continuing to trick AI systems into generating boobs and 9/11 memes. Oh,
humans. We spoke with investors to figure out whether the future of AI has hope for us beyond daft memes. (Spoiler alert: Yes.)
</item 42>

<item 43>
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
</item 43>

<item 44>
Mayo Clinic sees AI as 'transformative force' in health care, appoints Dr. Bhavik Patel as chief AI officer (FOX News - Health, 2023-10-10T09:30:18+00:00)
As well, AI can help enable the delivery of personalized medicine and proactive preventative care, he noted.

"By analyzing individual genetic makeup combined with lifestyle and environmental factors, treatments can be tailored to the unique needs of each patient,"
Patel said.

"And by predicting potential health issues before they manifest, we can guide patients on preventive measures, fundamentally changing our approach from cure to
prevention."

Potential risks and limitations

AI in health care also presents challenges and limitations , Patel acknowledged.

Because AI is a branch of science, it requires rigorous evaluation before it can be applied by doctors, he said.

AI HEART SCAN AIMS TO CATCH BLOCKAGES YEARS BEFORE SYMPTOMS: ‘UNBELIEVABLE BREAKTHROUGH’

"This ensures that we're not just implementing technology for the sake of innovation, but are truly enhancing patient care in a tangible, evidence-based
manner."

AI models also run the risk of bias, he warned.
</item 44>

<item 45>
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
</item 45>

<item 46>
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
</item 46>

<item 47>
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
</item 47>

<item 48>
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
</item 48>

<item 49>
The Blueprint of Regeneration: Scientists Discover How to Turn Stem Cells’ Fate (Revyuh Media, 2023-11-24T19:00:00+00:00)
How Do Intestinal Stem Cells Know Their Destiny? What Triggers Stem Cells to Repair Our Intestines? New Research Offers Answers

What Tells Intestinal Stem Cells to Regenerate? New Study Explains

Stem cells have the remarkable ability to transform and replenish dying or injured cells. Yet, the process by which they select their cellular identity in
particular scenarios remains a puzzle.

The research team led by Bon-Kyoung Koo at IMBA, in collaboration with the Institute for Basic Science, has pinpointed a previously unknown gene, Daam1. This
gene is critical for activating the formation of secretory cells in the intestines.

This breakthrough, documented in the November 24 issue of Science Advances, heralds a new chapter in the understanding of cancer.

Much like automobiles that require constant maintenance to remain operational, our bodies rely on the continual renewal of cells to sustain organ function.
</item 49>

<item 50>
A tale of two research institutes (TechCrunch, 2023-10-01T13:51:56+00:00)
Three years later, Pratt was named TRI’s CEO. Raibert continued as Boston Dynamics’ CEO until 2019, handing the reins over to longtime employee Rob Playter, who
managed the company’s shift to more commercial pursuits. Last year, Raibert (who still serves as BD’s chairman) founded the Boston Dynamics AI Institute. The
organization has a lot in common with TRI. Both are dedicated to pure research, with the backing of two major automakers (Toyota and Hyundai).

I recognize that “pure research” is a bit of a loaded term. The concept is certainly a hopeful one: finding a method that can sustain research outside of the
pressures of academia and corporate R&D.

Asked whether there is pressure from Toyota to productize, Pratt says, “There actually is not, and I’m not saying that just to be nice. I think one of the great
things about companies that have existed for long times is that this isn’t the first time that they’ve done R&D.
</item 50>
=== END ITEM id=f11e4b92de64062d ===

=== ITEM id=cbf1bf4a450ebc0a ===
Gold sentences and facts:
Sentence 0: This week, we cover Sam Altman backing a teen’s AI startup, Google’s hardware event (and first impressions of the Pixel 8 Pro), Flexport drama, and the ongoing FTX fallout.
  Fact 0.0: This week's coverage includes Sam Altman backing a teen's AI startup.
  Fact 0.1: This week's coverage includes Google's hardware event.
  Fact 0.2: This week's coverage includes first impressions of the Pixel 8 Pro.
  Fact 0.3: This week's coverage includes Flexport drama.
  Fact 0.4: This week's coverage includes the ongoing FTX fallout.
Sentence 1: Altman has been telling investors that he’s planning to launch a new venture, according to The Information.
  Fact 1.0: Sam Altman has been telling investors he is planning to launch a new venture.
  Fact 1.1: The Information reported this.
Sentence 2: Based on the board’s language and the way these giant tech companies work, this is the prevailing theory floating around right now.
  Fact 2.0: The prevailing theory is based on the board's language.
  Fact 2.1: The prevailing theory is based on the way giant tech companies work.
  Fact 2.2: The prevailing theory is floating around right now.

Retrieved items:
<item 1>
Sam Altman backs teens’ startup, Google unveils the Pixel 8 and TikTok tests an ad-free tier (TechCrunch, 2023-10-07T20:15:26+00:00)
And if you have, our thanks. Now, let’s get on with the news.

Most read

Altman backs teen entrepreneurs: Sam Altman is among the backers of an AI startup, founded by two teenagers, that’s aiming to assist businesses in automating
workflows in “previously unexplored” ways. Manish writes that Induced AI, founded this year, lets businesses input their back-office tasks in plain English and
converts the instructions to pseudo-code in real time.

Google unveils new hardware: This week was Google’s annual hardware event, where the search and consumer tech giant showed off what it’s been working on.
Christine wrote up a thorough roundup of the news, which included updates on the Pixel 8 and Pixel 8 Pro, Pixel Fold, Android 14, Pixel Buds, Google Assistant,
Bard, Pixel Watch 2 and other goodies.
</item 1>

<item 2>
A timeline of Sam Altman’s firing from OpenAI — and the fallout (TechCrunch, 2023-11-18T20:16:46+00:00)
Timeline of Sam Altman’s firing from OpenAI

November 29

Microsoft gains a board observer

Microsoft will gain representation on the new initial board of directors in the form of a non-voting observer, OpenAI announced. It wasn’t immediately clear who
this observer might be — only that they won’t have an official vote in board business.

November 21

Sam Altman, OpenAI reach agreement on return as CEO and ‘initial’ new board

In a sudden late announcement, OpenAI revealed that it and Altman “have reached an agreement in principle” for him to return as the company’s CEO. In addition
to Altman’s return, its new “initial” board will include former Salesforce chief executive Bret Taylor, former US Secretary of the Treasury Larry Summers and
Quora founder Adam D’Angelo.

We have reached an agreement in principle for Sam Altman to return to OpenAI as CEO with a new initial board of Bret Taylor (Chair), Larry Summers, and Adam
D'Angelo.
</item 2>

<item 3>
A timeline of Sam Altman’s firing from OpenAI — and the fallout (TechCrunch, 2023-11-18T20:16:46+00:00)
The Information, speaking to three sources formerly with the company, reports that they no longer expect the sale — led by Thrive Capital — to happen, or, if it
does, to come with a lesser valuation because of the recent turn of events.

Altman planning new venture

Altman has been telling investors that he’s planning to launch a new venture, according to The Information. Brockman is expected to join the effort — whatever
form it takes. (Possibly an AI chip startup.)

i love you all. today was a weird experience in many ways. but one unexpected one is that it has been sorta like reading your own eulogy while you’re still
alive. the outpouring of love is awesome. one takeaway: go tell your friends how great you think they are.
</item 3>

<item 4>
WTF is going on at OpenAI? We have theories (TechCrunch, 2023-11-18T00:09:53+00:00)
Some CEOs get a pass on things like having kids with direct reports, but not all.

Altman also has three siblings, and his younger sister Annie has publicly accused him of abuse. We have no way of evaluating these allegations, which involve
private matters.

Our read on the board’s language in dismissing Altman, however, is that it was not a legal or personal problem that provoked the action, but a professional or
business one.

We probably won’t know the full truth on this for a long time, as the characters in the drama are likely to be NDA’ed up. Per various whispers and leaks, an
all-hands meeting about the situation this afternoon didn’t produce any revelations beyond banal reassurances that the company is fine and they’ll get a fresh
CEO soon. Expect to hear a lot of rumors before we hear the real thing.
</item 4>

<item 5>
A timeline of Sam Altman’s firing from OpenAI — and the fallout (TechCrunch, 2023-11-18T20:16:46+00:00)
—

November 18

“Not … in response to malfeasance”

In an internal memo obtained by Axios sent Saturday morning, OpenAI COO Brad Lightcap said yesterday’s announcement “took [the management team] by surprise” and
that management had had “multiple conversations with the board to try to better understand the reasons and process behind their decision.” Discussions were
ongoing as of Saturday morning, per the memo.

“We can say definitively that the board’s decision was not made in response to malfeasance or anything related to our financial, business, safety, or
security/privacy practices,” Lightcap added. “This was a breakdown in communication between Sam and the board … We still share your concerns about how the
process has been handled, are working to resolve the situation, and will provide updates as we’re able.”

OpenAI’s funding in jeopardy

The planned sale of OpenAI employee shares that would value the startup at about $86 billion could be in jeopardy.
</item 5>

<item 6>
A timeline of Sam Altman’s firing from OpenAI — and the fallout (TechCrunch, 2023-11-18T20:16:46+00:00)
That’s according to Bloomberg, which in a brief — citing sources close to the matter — said that discussions are happening between Quora CEO Adam D’Angelo, one
current member of the OpenAI board, and Altman — and possibly other board members as well.

Board tensions boil over

The New York Times reports that, before his ousting, Sam Altman made a move to push out board member Helen Toner because he thought a paper she had co-written
was overly critical of OpenAI. That, among other issues, led to OpenAI’s current predicament. Speaking of, The Times indicates that negotiations to hire Altman
back continue — but that one major sticking point remaining is “guardrails” meant to improve Altman’s communication with the board.

—

November 20

Altman joins Microsoft

Sam Altman, Greg Brockman and colleagues announce that they’ll join Microsoft to lead a new AI research team.
</item 6>

<item 7>
OpenAI's ex-chairman accuses board of going rogue in firing Altman: 'Sam and I are shocked and saddened by what the board did' (Fortune,
2023-11-18T15:33:09+00:00)
He was recruited in 2014 to take lead of the startup incubator YCombinator.

“Sam is one of the smartest people I know, and understands startups better than perhaps anyone I know, including myself,” read YCombinator co-founder Paul
Graham’s 2014 announcement that Altman would become its president. Graham said at the time that Altman was “one of those rare people who manage to be both
fearsomely effective and yet fundamentally benevolent.”

OpenAI started out as a nonprofit when it launched with financial backing from Tesla CEO Elon Musk and others. Its stated aims were to “advance digital
intelligence in the way that is most likely to benefit humanity as a whole, unconstrained by a need to generate financial return.”

That changed in 2018 when it incorporated a for-profit business Open AI LP, and shifted nearly all its staff into the business, not long after releasing its
first generation of the GPT large language model for mimicking human writing.
</item 7>

<item 8>
A timeline of Sam Altman’s firing from OpenAI — and the fallout (TechCrunch, 2023-11-18T20:16:46+00:00)
one takeaway: go tell your friends how great you think they are. — Sam Altman (@sama) November 18, 2023

Investors pushing for Altman’s return

Investors — furious at the turn of events — are reportedly exerting pressure on OpenAI’s board to reinstate Altman, going so far as to recruit Microsoft.
Nadella is said to be sympathetic.

Board agrees to reverse course — in principle

The Verge reports that the board agreed in principle to resign and to allow Altman and Brockman to return. It waffled, however, missing a deadline yesterday by
which many OpenAI staffers were set to leave the company. Altman is said to be ambivalent about coming back and asking for “significant” governance changes.

—

November 17

Brockman demoted

Brockman says he got a text from Sutskever shortly after noon on Friday asking for a quick call.
</item 8>

<item 9>
OpenAI's ex-chairman accuses board of going rogue in firing Altman: 'Sam and I are shocked and saddened by what the board did' (Fortune,
2023-11-18T15:33:09+00:00)
Altman also co-founded Worldcoin, a biometric and cryptocurrency project that’s been scanning people’s eyeballs with the goal of creating a vast digital
identity and financial network.

___

Associated Press business writers Haleluya Hadero in New York, Kelvin Chan in London and Michael Liedtke and David Hamilton in San Francisco contributed to this
report.
</item 9>

<item 10>
Sam Altman ousted as OpenAI’s CEO (TechCrunch, 2023-11-17T20:41:13+00:00)
Altman has a long history steering OpenAI. After co-founding the company alongside Peter Thiel, LinkedIn cofounder Reid Hoffman and others, Altman, who formerly
headed startup accelerator Y Combinator and also holds a seat on the board at Worldcoin, the ambitious cryptocurrency project, initially served as a co-chair of
OpenAI alongside Elon Musk. Musk left in 2018 to avoid a conflict of interest with Tesla.

Altman over the past several months played an active role in attempting to shape regulators’ responses to AI, appearing at U.S. congressional hearings and
meeting personally with world leaders including President Joe Biden, German Chancellor Olaf Scholz and French President Emmanuel Macron, among others, on an
international policy tour.

More important than being one of the most brilliant and impactful people our industry has ever had Sam is one of the most generous and caring people I know.
I've never met someone who has supported and lifted up more people around them than him. Couldn't be a prouder brother.
</item 10>
=== END ITEM id=cbf1bf4a450ebc0a ===
