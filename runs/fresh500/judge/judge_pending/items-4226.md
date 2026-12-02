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

=== ITEM id=90d2659d4b90bf7c ===
Gold sentences and facts:
Sentence 0: Four weeks after that deal was struck – and four days after George filed the suit against JPMorgan – the official news arrived from the Office of the Governor.
  Fact 0.0: The deal was struck four weeks before the official news arrived from the Office of the Governor.
  Fact 0.1: George filed the suit against JPMorgan four days before the official news arrived from the Office of the Governor.
  Fact 0.2: The official news arrived from the Office of the Governor.
Sentence 1: Reece James was then lucky not to be dismissed for Chelsea in the 11th minute of injury-time after he elbowed Udogie in the face, yet VAR deemed it a simple incident and not a yellow or red card offence.
  Fact 1.0: Reece James was lucky not to be dismissed for Chelsea in the 11th minute of injury-time.
  Fact 1.1: Reece James elbowed Udogie in the face.
  Fact 1.2: VAR deemed Reece James's elbow on Udogie a simple incident.
  Fact 1.3: VAR did not deem the incident a yellow or red card offence.

Retrieved items:
<item 1>
Attorney general going after Jeffrey Epstein's estate says she was fired for her dogged pursuit: 'My bar license, my integrity were more important to me'
(Fortune, 2023-11-17T21:59:14+00:00)
Epstein lobbied to relax rules that were imposed on him as a sex offender, with mixed success. He also received $300 million in tax breaks from the territory’s
Economic Development Commission, some of them while now-Governor Bryan was EDC chairman. Neither Bryan nor any other official has been accused of any
wrongdoing.

Web of Influence

Epstein spun his web influence over the islands in order to protect himself and hide his dark secrets, George says.

Despite the lurid record and all the stories surrounding Epstein, George says she wasn’t aware of the scale of his crimes when she was named attorney general in
2019, less than two months before Epstein was arrested at New Jersey’s Teterboro Airport after flying from Paris.

It didn’t take her long to find out. She was only a few weeks into the job when news reporters began calling.
</item 1>

<item 2>
Attorney general going after Jeffrey Epstein's estate says she was fired for her dogged pursuit: 'My bar license, my integrity were more important to me'
(Fortune, 2023-11-17T21:59:14+00:00)
She still can’t shake eerie absurdity of seeing a dentist’s chair inside the luxury island villa.

In the end, the Epstein estate settled. The other battles would soon follow.

George didn’t get much time to celebrate. Four weeks after that deal was struck – and four days after George filed the suit against JPMorgan – the official news
arrived from the Office of the Governor.

It was New Year’s Eve. George was cooking callaloo, Caribbean greens, at her father’s house. A security officer arrived at the door and handed her a letter.

Denise George, the 16th attorney general of the US Virgin Islands, had been summarily dismissed.
</item 2>

<item 3>
Attorney general going after Jeffrey Epstein's estate says she was fired for her dogged pursuit: 'My bar license, my integrity were more important to me'
(Fortune, 2023-11-17T21:59:14+00:00)
George says she was willing to try. Around St. Thomas, she has a reputation as a straightshooter. The former public-corruption attorney stops short of pointing
to official wrongdoing. But on this sticky August day, in her gold-buttoned blazer, she makes clear that she, for one, wouldn’t tolerate it.

“If I have to lose my job to avoid being part of a conspiracy to cover something up, I would do it,” George says. “My bar license, my integrity were more
important to me. I wasn’t going to compromise that.”

When Epstein was found dead a few months later in his cramped Manhattan jail cell, George saw an opening. Epstein had quietly set up a trust in the Virgin
Islands as a repository of his personal fortune, valued at $577 million at the time of his death. George decided to go after the estate and those who might have
helped Epstein.
</item 3>

<item 4>
Everton players and fans will be fired up by points penalty, asserts Sean Dyche (The Guardian, 2023-11-24T22:30:32+00:00)
Sean Dyche is confident Everton’s season will not be derailed by their 10-point penalty for breaching Premier League financial rules but has warned his players
that they cannot rely on the club’s appeal to rescue them from another relegation battle.

The Everton manager said he was shocked and aggrieved by an independent commission’s decision to impose the biggest sporting sanction in Premier League history
for a £19.5m overspend in 2021-22. Dyche was ill while on holiday in Dubai when informed of the punishment by Everton’s director of football, Kevin Thelwell. He
described the deduction as both disproportionate and unjust.

Dyche addressed the first-team squad at Everton’s Finch Farm training ground on Friday morning, once they had all returned from international duty. Players
reacted to last Friday’s news by sharing defiant messages on their WhatsApp group.
</item 4>

<item 5>
Attorney general going after Jeffrey Epstein's estate says she was fired for her dogged pursuit: 'My bar license, my integrity were more important to me'
(Fortune, 2023-11-17T21:59:14+00:00)
In the end the estate returned $80 million in tax incentives, agreed to pay half a million to remediate environmental damage to one of Epstein’s islands,
committed half the proceeds from the future sale of Little St James and established a victims’ compensation fund.

Officially, George, not the governor, was in charge of making the legal calls. But Bryan was still her boss and held the purse strings. It was a delicate
balance, George said.

Trying to untangle a half-billion-dollar estate is a formidable task under the best of circumstances. It was even harder given the code of silence still
surrounding the dead financier. Many of Epstein’s employees had signed nondisclosure agreements. Some alerted the estate’s lawyers the moment investigators
reached out. On Little St. Jeff, groundskeepers avoided eye contact when authorities approached.

George herself traveled to Little St. Jeff. She still can’t shake eerie absurdity of seeing a dentist’s chair inside the luxury island villa.
</item 5>

<item 6>
Pochettino looks past James mistake and stakes future on his ‘Chelsea DNA’ (The Guardian, 2023-10-20T21:30:28+00:00)
It was the moment when Reece James simply could not handle the frustration. Named by Mauricio Pochettino as the Chelsea captain, James had not played since the
opening weekend draw with Liverpool at Stamford Bridge when he injured a hamstring. Now, he seethed from the sideline as his team lost 1-0 at home to Aston
Villa, a game in which his replacement, Malo Gusto, was controversially sent off.

It was 24 September, Chelsea’s second home Premier League defeat on the spin after the one against Nottingham Forest and they were booed off again. James would
lose his cool with an official in the tunnel and, when a Football Association charge was announced three days later for abusive conduct, it felt like only a
matter of time before he was given a one-match ban.

It did not come in time for Chelsea’s visit to Fulham on 2 October, when James was still injured. That would have been too simple.
</item 6>

<item 7>
Attorney general going after Jeffrey Epstein's estate says she was fired for her dogged pursuit: 'My bar license, my integrity were more important to me'
(Fortune, 2023-11-17T21:59:14+00:00)
His office didn’t respond to requests for comment.

This much is sure: Over all the years Epstein sex-trafficked and sexually abused dozens of underage girls and young women, he projected money and influence
through Virgin Islands as if the territory were his private fief.

He cultivated politicians, donated heavily to campaigns and forged close ties with a powerful and well-connected local law firm. Cecile de Jongh, wife of one of
Bryan’s predecessors as governor, John de Jongh, even worked for Epstein. She served as his office manager and unofficial political emissary. Mrs de Jongh
declined to comment for this story.

During her deposition as part of the JPMorgan litigation, Mrs de Jongh was asked about seeking enrollment in English classes for women at Epstein’s request. She
said she never saw anyone under distress and “would never do anything to harm anyone, or aid and abet anyone in harming someone.”
</item 7>

<item 8>
Attorney general going after Jeffrey Epstein's estate says she was fired for her dogged pursuit: 'My bar license, my integrity were more important to me'
(Fortune, 2023-11-17T21:59:14+00:00)
George decided to go after the estate and those who might have helped Epstein.

“He is dead,” she thought to herself, “but his accomplices must be alive.”

The law firm representing the estate: Kellerhals Ferguson Kroblin, the same one Epstein had used for years here, and the same one with connections to Governor
Bryan. In court filings, the firm quickly blasted the Virgin Islands for sitting on its hands while Epstein was alive.

Kellerhals did not respond to a request for comment.

The governor gave his blessing when George indicated she wanted to launch a civil enforcement action against the estate. But the tone shifted when the
litigation dragged on into a second year.

Privately, Bryan expressed frustration. He wanted to know why it was taking so long to settle with Epstein’s estate.

George claimed the civil racketeering case was complex and warranted a resolution that at least in part met Epstein’s myriad of wrongdoings in the USVI.
</item 8>

<item 9>
Donald Trump defrauded banks with 'fantasy' to build his real estate empire, judge rules in a major repudiation against the former president (Fortune,
2023-09-26T21:11:15+00:00)
Engoron’s ruling, in a phase of the case known as summary judgment, resolves the key claim in James’ lawsuit, but six others remain.

Engoron is slated to hold a non-jury trial starting Oct. 2 before deciding on those claims and any punishments he may impose. James is seeking $250 million in
penalties and a ban on Trump doing business in New York, his home state. The trial could last into December, Engoron has said.

Trump’s lawyers had asked the judge to throw out the case, which he denied. They contend that James wasn’t legally allowed to file the lawsuit because there
isn’t any evidence that the public was harmed by Trump’s actions. They also argued that many of the allegations in the lawsuit were barred by the statute of
limitations.

Engoron, noting that he had “emphatically rejected” those arguments earlier in the case, equated them to the “time-loop in the film ‘Groundhog Day.'”
</item 9>

<item 10>
Attorney general going after Jeffrey Epstein's estate says she was fired for her dogged pursuit: 'My bar license, my integrity were more important to me'
(Fortune, 2023-11-17T21:59:14+00:00)
The place is empty. On the silver chain round her neck hangs a gift from her husband: a pendant in the shape of the scales of justice.

Epstein’s estate was the first to settle with the Virgin Islands. A year ago, it agreed to pay $105 million, plus half the proceeds from the sale of Little St.
James, AKA “Little St. Jeff,” the private island where authorities allege some of Epstein’s crimes took place.

Then, last January, Wall Street billionaire Leon Black settled for $62.5 million. Next came JPMorgan Chase., in September, for $75 million. None of the parties
admitted to wrongdoing. All of them declined to comment for this story.

Without those cases, the world may have never glimpsed some of the secrets Epstein and his circle harbored, or the depths of his influence here in the
Caribbean.
</item 10>

<item 11>
Breaking down each VAR intervention from wild first half of Tottenham vs Chelsea officiated by Michael Oliver (Sporting News, 2023-11-06T22:06:19+00:00)
Chelsea have a THIRD goal disallowed as Sterling is offside 🤯 pic.twitter.com/brMes6qQQ7 — Mail Sport (@MailSport) November 6, 2023

Reece James avoids red card despite elbow to Destiny Udogie

While two Tottenham defenders escaped an early shower earlier in the match for incidents that could have potentially seen them off, Chelsea also had a player
avoid further punishment just before halftime.

Reece James caught Destiny Udogie in the face with a trailing elbow while challenging for a bouncing ball in the air. Referees have been strict with incidents
such as these, and it was surprising to see James get away with just a yellow card.

The incident was indeed reviewed, but the VAR official did not ultimately advise a check for Michael Oliver.
</item 11>

<item 12>
Attorney general going after Jeffrey Epstein's estate says she was fired for her dogged pursuit: 'My bar license, my integrity were more important to me'
(Fortune, 2023-11-17T21:59:14+00:00)
Subject: The Epstein files. Message: Wrap them up — ASAP.

One after another, the texts, calls and emails rolled in.

Denise George knew from the beginning that she was going up against powerful players on Wall Street over their supposed links to Jeffrey Epstein. But she soon
sensed that she was also up against forces here at home, in the US Virgin Islands, where the financier seemed to have preyed on women and girls with impunity.

People in St. Thomas wanted the Epstein scandal — and the uncomfortable questions it was raising — to go away, and fast. But George says she needed time. She
was fired as attorney general after spending more than three years trying to seek justice.

Correspondence about the case obtained by Bloomberg News underscores the sense of urgency within the local government and the pressure George came under.
Hundreds of pages of court documents offer a window into details about Epstein’s web of influence in the US territory.
</item 12>

<item 13>
Attorney general going after Jeffrey Epstein's estate says she was fired for her dogged pursuit: 'My bar license, my integrity were more important to me'
(Fortune, 2023-11-17T21:59:14+00:00)
She was only a few weeks into the job when news reporters began calling. They wanted to know if authorities in the US Virgin Islands were investigating what
Epstein had been up to for all those years on Little St. Jeff.

They weren’t.

Around the same time, Governor Bryan, who was sworn in in 2019, told George that Epstein had made a request: He wanted a new waiver to loosen certain
restrictions placed on him as a convicted sex-offender, according to court filings. Epstein, for instance, had to give the Virgin Islands 21 days’ notice when
he planned to travel.

“In my head I am thinking, Relax?” George recalls. “If anything, wouldn’t you say, Tighten them?”

A previous attorney general had granted such a waiver but later it had been revoked. Epstein wanted a new one, George testified during a deposition earlier this
year.

Governor Bryan told her that Epstein’s lawyers would be in touch, she said.
</item 13>

<item 14>
Attorney general going after Jeffrey Epstein's estate says she was fired for her dogged pursuit: 'My bar license, my integrity were more important to me'
(Fortune, 2023-11-17T21:59:14+00:00)
To George, the message was clear: Bury the Epstein scandal once and for all.

“It was very professional but we did have very different values and that created a lot of contention between us throughout the course of the Epstein
investigation and other matters as well,” she said.

After George was dismissed last December, Governor Albert Bryan Jr. was clear: He was eager to put the entire scandal behind the US Virgin Islands.

“If we never mention Jeffrey Epstein again, that would be good for me,” Bryan told The St. Thomas Source. At the time, his office said George’s dismissal was
unrelated to her pursuit of JPMorgan. But Bryan later said he couldn’t have an attorney general launching lawsuits he didn’t know about. His office didn’t
respond to requests for comment.
</item 14>

<item 15>
Attorney general going after Jeffrey Epstein's estate says she was fired for her dogged pursuit: 'My bar license, my integrity were more important to me'
(Fortune, 2023-11-17T21:59:14+00:00)
Emails that surfaced in the litigation, for instance, revealed Epstein’s unusually close relationship with Jes Staley, a top banker at JPMorgan Chase & Co. who
went on to run Barclays Plc.

JPMorgan had alleged in court that Staley failed to alert the bank of all he knew about Epstein. Staley – who swapped sexually suggestive emails about young
women with Epstein and visited Little St. Jeff, according to emails filed in court — hasn’t been accused of wrongdoing by the authorities. Lawyers for Staley
claim he had no decision-making authority over Epstein’s JPMorgan accounts.

In a nutshell, George’s story behind these stories is this:

She felt pressure from the territory’s governor to quickly settle the Epstein cases and move on. To George, the message was clear: Bury the Epstein scandal once
and for all.
</item 15>

<item 16>
Attorney general going after Jeffrey Epstein's estate says she was fired for her dogged pursuit: 'My bar license, my integrity were more important to me'
(Fortune, 2023-11-17T21:59:14+00:00)
Governor Bryan told her that Epstein’s lawyers would be in touch, she said. They happened to work for Kellerhals Ferguson Kroblin, according to the former
prosecutor, the same local firm that supported his gubernatorial campaign.

Erika Kellerhals, who requested the waiver on Epstein’s behalf, had hosted a $1,000-a-head fundraiser for Bryan along with partner Greg Ferguson in 2018.
Ferguson later was appointed to Bryan’s transition committee for economic regulation, according to a local press report.

Governor Bryan texted George in May 2019, she testified in a deposition, telling her to make a decision. She denied Epstein’s request.

George later testified that she thought Epstein was “flexing his political influence over or with the governor” rather than going through the usual channels.

Given Epstein’s apparent influence in Virgin Islands, who would want to rock the boat? George says she was willing to try. Around St.
</item 16>

<item 17>
Donald Trump defrauded banks with 'fantasy' to build his real estate empire, judge rules in a major repudiation against the former president (Fortune,
2023-09-26T21:11:15+00:00)
The company was fined $1.6 million. One of the executives, Trump’s longtime finance chief Allen Weisselberg, pleaded guilty and served five months in jail. He
is a defendant in James’ lawsuit and gave sworn deposition testimony for the case in May.

James’ lawsuit does not carry the potential of prison time, but could complicate his ability to transact real estate deals. It could also stain his legacy as a
developer.

James has asked Engoron to ban Trump and his three eldest children from ever again running a company based New York. She also wants Trump and the Trump
Organization barred from entering into commercial real estate acquisitions for five years, among other sanctions. The $250 million in penalties she is seeking
is the estimated worth of benefits derived from the alleged fraud, she said.
</item 17>

<item 18>
Is the Coverage on Taylor Swift and Travis Kelce’s Romance Nothing but Hype or a Pivotal Shift in NFL’s Century-Old Game Plan Towards Global Recognition?
(Essentially Sports, 2023-10-25T21:30:41+00:00)
Revisiting the NBA caricature back in time, the New York Knicks became the first all-Black team in 1979. But their fans made their disapproval very apparent.
“It wasn’t so much New York attitudes, but fans around the league let you know how they felt about you as an opponent and as a Black man as well,” Knicks star
Earl Monroe told Newsday.

USA Today via Reuters May 15, 2021; San Antonio, Texas, USA; Phoenix Suns forward Torrey Craig (12) and San Antonio Spurs forward Keldon Johnson (3) fight for
loose ball as Suns guards Devin Booker (1) and Chris Paul (3) look on in the third quarterat AT&T Center. Mandatory Credit: Scott Wachter-USA TODAY Sports

We could list out all the scandals, fights, and controversies here, but you get the idea.
</item 18>

<item 19>
Is the Coverage on Taylor Swift and Travis Kelce’s Romance Nothing but Hype or a Pivotal Shift in NFL’s Century-Old Game Plan Towards Global Recognition?
(Essentially Sports, 2023-10-25T21:30:41+00:00)
Billionaire entrepreneur Mark Cuban, who paid $1.8 million (approx.) in penalties on behalf of his team, the Dallas Mavericks, fondly remembered the former NBA
commissioner David Stern, on his death in January 2020. Stern came and instituted an anti-drug agreement and even banned All-Star player Michal Richardson for
life for drug abuse. The revitalized image of the NBA helped rake in the moolah from sponsors and made it more appealing to fans. He even went against the tide
to open up the Olympic basketball competition to NBA players resulting in the famous “Dream Team” of 1992. America has never failed to win a medal in the 19
Olympic basketball games that it has played since then.

ADVERTISEMENT Article continues below this ad

The NFL has had its fair share of, um, let’s say, “bumps” down the road as well.
</item 19>

<item 20>
Attorney general going after Jeffrey Epstein's estate says she was fired for her dogged pursuit: 'My bar license, my integrity were more important to me'
(Fortune, 2023-11-17T21:59:14+00:00)
George was the driving force behind three high-profile legal battles involving Epstein, the Svengali who courted a wide circle of rich and powerful men – from
Bill Gates to Prince Andrew – even after he was branded a sex offender.

On this rain-drenched Tuesday in the Caribbean, George is telling her story about those landmark cases, which reverberated like a thunderclap through the power
corridors of business and politics. Even now, four years after Epstein died by suicide in a Manhattan jail cell, it’s hard to shake the feeling that a code of
silence, a sort of omerta, hangs over his affairs here.

George, 64, is sitting inside a poolside restaurant at a flamingo-pink hotel, overlooking the rooftops of St. Thomas. It’s mid-summer in the tropics, low season
here. The place is empty.
</item 20>
=== END ITEM id=90d2659d4b90bf7c ===

=== ITEM id=8efd051932b06058 ===
Gold sentences and facts:
Sentence 0: But it didn’t release the full model, Gemini Ultra — only a “lite” version called Gemini Pro.
  Fact 0.0: Google did not release the full model, Gemini Ultra.
  Fact 0.1: Google released only a 'lite' version called Gemini Pro.
Sentence 1: The case, filed by Arkansas-based publisher Helena World Chronicle, argues that Google “siphons off” news publishers’ content, their readers and ad revenue through anticompetitive means.
  Fact 1.0: Helena World Chronicle, an Arkansas-based publisher, filed the case.
  Fact 1.1: The case argues that Google 'siphons off' news publishers' content.
  Fact 1.2: The case argues that Google siphons off news publishers' readers and ad revenue through anticompetitive means.

Retrieved items:
<item 1>
News publisher files class action antitrust suit against Google, citing AI’s harms to their bottom line (TechCrunch, 2023-12-15T17:56:02+00:00)
A Google spokesperson offered a statement on the lawsuit, saying “This lawsuit is meritless. People have many ways to access information and news content today
– through publishers’ websites, dedicated apps, social media platforms, print papers and more. Google links people to publishers’ websites more than 24 billion
times each month – at no cost to them.”

The complaint is available below.

Helena World Chronicle, LLC v. Google LLC and Alphabet Inc by TechCrunch on Scribd

Editor’s note: This post was updated after publication with a statement provided by Google on Friday evening.
</item 1>

<item 2>
News publisher files class action antitrust suit against Google, citing AI’s harms to their bottom line (TechCrunch, 2023-12-15T17:56:02+00:00)
When online magazine The Atlantic modeled what would happen if Google integrated AI into search, it found that 75% of the time the AI would answer the user’s
query without requiring a click-through to its website, losing it traffic. This could have a major impact on publishers’ traffic going forward, as Google today
drives nearly 40% of their traffic, according to data from Similarweb.

Some publishers are now trying to get ahead of the problem. For example, Axel Springer just this week inked a deal with OpenAI to license its news for AI model
training. But overall, publishers believe they’ll lose somewhere between 20-40% of their website traffic when Google’s AI products fully roll out, The WSJ’s
report noted.

The lawsuit reiterates this concern, claiming that Google’s recent advances in AI-based search were implemented with “the goal of discouraging end-users from
visiting the websites of Class members who are part of the digital news and publishing line of commerce.”
</item 2>

<item 3>
Deepfake election risks trigger EU call for more generative AI safeguards (TechCrunch, 2023-09-26T17:26:57+00:00)
The EU’s voluntary anti-disinformation Code has 44 signatories in all — covering not just major social media and search platforms such as the aforementioned
giants but entities from across the ad industry and civil society organizations involved in fact-checking.

Google

On generative AI, Google’s report discusses “recent progress in large-scale AI models” which it suggests has “sparked additional discussion about the social
impacts of AI and raised concerns on topics such as misinformation”. The tech giant is an early adopter of generative AI in search — via its Bard chatbot.

“Google is committed to developing technology responsibly and has published AI Principles to guide our work, including application areas we will not pursue,” it
writes in summary on the topic, adding: “We have also established a governance team to put them into action by conducting ethical reviews of new systems,
avoiding bias and incorporating privacy, security and safety.

“Google Search has published guidance on AI-generated content, outlining its approach to maintaining a high standard of information quality and the overall
helpfulness of content on Search.
</item 3>

<item 4>
News publisher files class action antitrust suit against Google, citing AI’s harms to their bottom line (TechCrunch, 2023-12-15T17:56:02+00:00)
The case also arrives alongside the filing of the U.S. Justice Department’s lawsuit against Google for monopolizing digital ad technologies, and references the
2020 Justice Department’s civil antitrust suit over search and search advertising (which are different markets from digital ad technologies in the more recent
suit).

“The anticompetitive effects of Google’s scheme cause profound harm to competition, to consumers, to labor, and to a democratic free press,” reads an
announcement posted to the website of the law firm handling the case, Hausfeld.

“Plaintiff Helena World Chronicle, LLC invokes the Sherman Act and Clayton Act to seek class-wide monetary and injunctive relief to restore and ensure
competition for digital news and reference publishing and set up guardrails to preserve a free marketplace of ideas in the new era of artificial intelligence,”
it states.

A Google spokesperson offered a statement on the lawsuit, saying “This lawsuit is meritless.
</item 4>

<item 5>
News publisher files class action antitrust suit against Google, citing AI’s harms to their bottom line (TechCrunch, 2023-12-15T17:56:02+00:00)
A new class action lawsuit filed this week in the U.S. District Court in D.C. accuses Google and parent company Alphabet of anticompetitive behavior in
violation of U.S. antitrust law, the Sherman Act, and others, on behalf of news publishers. The case, filed by Arkansas-based publisher Helena World Chronicle,
argues that Google “siphons off” news publishers’ content, their readers and ad revenue through anticompetitive means. It also specifically cites new AI
technologies like Google’s Search Generative Experience (SGE) and Bard AI chatbot as worsening the problem.

In the complaint, Helena World Chronicle, which owns and publishes two weekly newspapers in Arkansas, argues that Google is “starving the free press” by sharing
publishers’ content on Google, losing them “billions of dollars.”

In addition to new AI technologies, the suit points to Google’s older question-and-answer technologies, like the “Knowledge Graph” launched in May 2012, as part
of the problem.
</item 5>

<item 6>
How the OpenAI fiasco could bolster Meta and the ‘open AI’ movement (TechCrunch, 2023-11-21T15:50:50+00:00)
Countless startups and scale-ups have built businesses atop OpenAI’s proprietary GPT-X large language models (LLMs), and over the weekend hundreds of OpenAI
customers reportedly started contacting OpenAI’s rivals, which include Anthropic, Google and Cohere, concerned that their own businesses might be impacted if
OpenAI was to disintegrate overnight.

Over-reliance

The panic has been palpable. But there are precedents from elsewhere in the technology sphere, perhaps most notably that of the cloud computing industry, which
became renowned for the way it locked companies in to centralized, vortex-like silos.

“Part of the frenzy around the future of OpenAI is due to too many startups over-relying on their proprietary models,” Luis Ceze, University of Washington
computer science professor and OctoML CEO, told TechCrunch in an emailed statement. “It’s dangerous to put all your chips in one basket — we saw that in the
early cloud days which led to companies shifting to multi-cloud and hybrid environments.”
</item 6>

<item 7>
Sam Altman backs teens’ startup, Google unveils the Pixel 8 and TikTok tests an ad-free tier (TechCrunch, 2023-10-07T20:15:26+00:00)
She claimed X was seeing 500 million posts per day on the platform. So who’s right? Beats us.

Former NSA director’s startup shutters: IronNet, a once-promising cybersecurity startup founded by a former NSA director, has shuttered and laid off its
remaining staff following its collapse. The Virginia-based IronNet was founded in 2014 by retired four-star general Keith Alexander and had raised more than
$400 million in funding. But IronNet failed to gain traction after going public in August 2021, and its stock price continued to steeply decline in the wake of
an initial spike.

Audio

On the hunt for a new podcast to listen to while you work out, do the dishes or rake the leaves (now that fall’s arrived)? Look no further than TechCrunch’s
roster, which covers the world of startups, the blockchain and more.
</item 7>

<item 8>
6 VCs explain how startups can capture and defend marketshare in the AI era (TechCrunch, 2023-10-13T20:01:40+00:00)
You cannot escape conversations about AI no matter how far or fast you run. Hyperbole abounds around what current AI tech will be able to do (revolutionize
every industry!) and what current AI tech will be able to do (take over the world!). Closer to the ground, TechCrunch+ is working to understand where startups
might find footholds in the market by levering large language models (LLMs), a recent and impactful new method of creating artificially intelligent software.

How AI will play in startup land is not a new topic of conversation. A few years back, one venture firm asked how AI-focused startups would monetize and whether
they would suffer from impaired margins due to costs relating to running models on behalf of customers. That conversation died down, only to come roaring back
in recent quarters as it became clear that while LLM technology is quickly advancing, it’s hardly cheap to run in its present form.

But costs are only one area where we have unanswered questions.
</item 8>

<item 9>
How the OpenAI fiasco could bolster Meta and the ‘open AI’ movement (TechCrunch, 2023-11-21T15:50:50+00:00)
LeCun et al. disagree.

“Yes, openly available models come with risks and vulnerabilities — AI models can be abused by malicious actors or deployed by ill-equipped developers,” the
letter acknowledged. “However, we have seen time and time again that the same holds true for proprietary technologies — and that increasing public access and
scrutiny makes technology safer, not more dangerous. The idea that tight and proprietary control of foundational AI models is the only path to protecting us
from society-scale harm is naive at best, dangerous at worst.”

On a personal level, LeCun has accused the big-name AI players of trying to secure “regulatory capture of the AI industry” by lobbying against open AI R&D. And
on a company level, Meta is doing all it can to encourage collaboration and “openness,” recently partnering with Hugging Face to launch a new startup
accelerator designed to spur adoption of open source AI models.

But OpenAI was — up until last week, at least — still the AI darling everyone wanted to dance with.
</item 9>

<item 10>
News publisher files class action antitrust suit against Google, citing AI’s harms to their bottom line (TechCrunch, 2023-12-15T17:56:02+00:00)
In addition to damages, the suit is asking for an injunction that would require Google to obtain consent from publishers to use their website data to train its
general artificial intelligence products including Google’s own and those of rivals. It also asks Google to allow publishers who opt out of SGE to still show up
in Google search results, among other things.

The U.S. lawsuit follows an agreement Google reached last month with the Canadian government which would see the search giant paying Canadian media for use of
their content. Under the terms of the deal, Google will provide $73.5 million (100 million Canadian dollars) every year to news organizations in the country,
with funds distributed based on the news outlets’ headcount. Negotiations with Meta are still unresolved, though Meta began blocking news in Canada in August,
in light of the pressure to pay for the content under the new Canadian law.

The case also arrives alongside the filing of the U.S.
</item 10>

<item 11>
OpenAI hosts a dev day, TechCrunch reviews the M3 iMac and MacBook Pro, and Bumble gets a new CEO (TechCrunch, 2023-11-11T21:15:53+00:00)
The idea, O’Hara said, is to rethink social networking from the ground up.

Ford shutters SaaS app for field work: Ford has shut down VIIZR, a software-as-a-service company that, along with Salesforce, built an app to help tradespeople
like plumbers, locksmiths and electricians to schedule field appointments, send invoices and manage customers, Kirsten reports. VIIZR, which was announced in
December 2021, was a separate company majority owned by Ford, with Salesforce as a minority investor.

Apple bets on generative AI: Apple CEO Tim Cook pushed back against the notion that the company was behind in AI on Apple’s Q4 earnings call with investors, as
he highlighted technology developments that Apple had made recently that “would not be possible without AI.” Cook also said that Apple was working on generative
AI technologies, lending credence to reports suggesting the company is on track to spend $1 billion per year on developing generative AI products.
</item 11>

<item 12>
Sam Altman backs teens’ startup, Google unveils the Pixel 8 and TikTok tests an ad-free tier (TechCrunch, 2023-10-07T20:15:26+00:00)
For $4.99, subscribers get an ad-free experience on TikTok — no other strings attached. But don’t look for the option to arrive anytime soon. TikTok says that
it’s piloting the plan in a single, English-speaking market outside the U.S. for now.

LinkedIn leans into AI tools: LinkedIn this week unveiled a string of new AI features spanning its job hunting, marketing and sales products, Ingrid writes.
They include a big update to its Recruiter talent sourcing platform, with AI assistance built into it throughout; an AI-powered LinkedIn Learning coach; and a
new AI-powered tool for marketing campaigns.

Musk comes clean about X’s metrics — maybe: In September, Elon Musk said that X users were generating a lot of content — creating 100 million to 200 million
posts every day, excluding retweets. But speaking at an event this week, X CEO Linda Yaccarino offered a contradictory figure.
</item 12>

<item 13>
Google fakes an AI demo, Grand Theft Auto VI goes viral and Spotify cuts jobs (TechCrunch, 2023-12-09T21:16:17+00:00)
Most read

AI, faked: Google unveiled a new flagship AI model this week called Gemini. But it didn’t release the full model, Gemini Ultra — only a “lite” version called
Gemini Pro. In a press briefing and blog posts, Google touted Gemini’s coding capabilities and multimodal prowess, claiming that the model can understand
images, audio and videos just as well as text. But Gemini Pro — which is strictly text-in, text-out — has proven to be mistake-prone. And in a worse look for
Google, the company was caught faking a Gemini demo by tuning text prompts with still images off camera.

Offensive notebooks: In another Google PR blunder, people who attended the company’s K&I Black Summit in August were given third-party notebooks containing
highly insensitive language. My colleague Dominic-Madori writes that the inside of the notebooks were printed with the phrase “I was just cotton the moment, but
I came back to take your notes” (emphasis ours).
</item 13>

<item 14>
News publisher files class action antitrust suit against Google, citing AI’s harms to their bottom line (TechCrunch, 2023-12-15T17:56:02+00:00)
“When a user searches for information on a topic, Google displays a ‘Knowledge Panel’ to the right of the search results. This panel contains a summary of
content drawn from the Knowledge Graph database,” the complaint states. “Google compiled this massive database by extracting information from Publishers’
websites — what Google calls ‘materials shared across the web’ —and from ‘open source and licensed databases,'” it says.

By 2020, the Knowledge Graph had grown to 500 billion facts about 5 billion entities. But much of the “collective intelligence” that Google tapped into was
content “misappropriated from Publishers,” the complaint alleges.

Other Google technologies, like “Featured Snippets” where Google algorithmically extracts answers from webpages, were also cited as shifting traffic away from
publishers’ websites.

More importantly, perhaps, is the suit’s tackling of how AI will impact publishers’ businesses. The problem was recently detailed in a report on Thursday by The
Wall Street Journal, which led with a shocking statistic.
</item 14>

<item 15>
How the OpenAI fiasco could bolster Meta and the ‘open AI’ movement (TechCrunch, 2023-11-21T15:50:50+00:00)
On the surface, Microsoft is currently looking like the biggest winner amidst the OpenAI turmoil, as it was already apparently looking to reduce its reliance on
OpenAI even though it remains once of its major shareholders. But Facebook’s parent Meta could also stand to benefit, as businesses pursue multi-modal
strategies or models with a more “open” ethos embedded.

“Open source today offers a wide variety of models for companies to essentially diversify,” Ceze added. “By doing so, these startups can quickly pivot and
minimize risk. There is also a major upside — many of these models already outperform the likes of OpenAI’s in terms [of] price-performance and speed.”

A leaked internal memo from Google earlier this year seemed to express fears that despite the huge advances made by proprietary LLM models from the likes of
OpenAI, open source AI would ultimately trump them all. “We have no moat, and neither does OpenAI,” the document noted.
</item 15>

<item 16>
News publisher files class action antitrust suit against Google, citing AI’s harms to their bottom line (TechCrunch, 2023-12-15T17:56:02+00:00)
SGE, it argues, offers web searchers a way to seek information in a conversational mode, but ultimately keeps users in Google’s “walled garden” as it
“plagiarizes” their content. Publishers also can’t block SGE because it uses the same web crawler as Google’s general search service, GoogleBot.

Plus, it says Google’s Bard AI was trained on a dataset that included “news, magazine and digital publications,” citing both a 2023 report from the News Media
Alliance and a Washington Post article about AI training data for reference. (The Post, which worked with researchers at the Allen Institute for AI, had found
that News and Media sites were the third largest category of AI training data.)

The case points to other concerns, too, like changing AdSense rates and evidence of improper spoliation of evidence on Google’s part, by its destruction of chat
messages — an issue raised in the recent Epic Games lawsuit against Google over app store antitrust issues, which Epic won.
</item 16>

<item 17>
Founders, are events useful? (TechCrunch, 2023-10-13T19:05:37+00:00)
(Spoiler alert: Yes.)

Rumors are swilling that OpenAI may be considering developing its own AI chips. That’s going to get interesting, especially if you’ll recall that Nvidia’s
ongoing stock market rally is likely driven by the current boom in AI. The company’s ChatGPT’s mobile app hit a record $4.6 million in revenue last month, but
growth is slowing. Oh, and there’s no need to shed tears for Nvidia quite yet; Brian’s piece breaking down how Nvidia became a major player in robotics is super
interesting.

Adobe has doubled down on its Firefly generative AI models. This week, Frederic covered how the software can now generate more realistic images and can help
artists create vector graphics in Illustrator. Neato.

More on the AI front

If AI can’t go to the mountain, the mountain will come to AI: Dutch startup Tidalflow exits stealth with backing from Google’s Gradient Ventures. It is aiming
to help any software play nice with ChatGPT and other LLM ecosystems.
</item 17>

<item 18>
Sam Altman backs teens’ startup, Google unveils the Pixel 8 and TikTok tests an ad-free tier (TechCrunch, 2023-10-07T20:15:26+00:00)
Hiya, folks, and welcome to Week in Review (WiR), TechCrunch’s digest of the past week in tech news. It’s TC’s column that highlights the major stories over the
past few days, and — we humbly submit — it’s a darn useful resource for folks on the go.

This week, we cover Sam Altman backing a teen’s AI startup, Google’s hardware event (and first impressions of the Pixel 8 Pro), Flexport drama, and the ongoing
FTX fallout. Also on the agenda: Gmail’s harsher rules to prevent spam, TikTok testing an ad-free subscription plan, and LinkedIn going big on AI tools. And
that’s not all.

If you haven’t, sign up here to get WiR in your inbox every Saturday. And if you have, our thanks. Now, let’s get on with the news.
</item 18>

<item 19>
ChatGPT: Everything you need to know about the AI-powered chatbot (TechCrunch, 2023-09-28T20:03:39+00:00)
In its privacy policy, the ChatGPT maker makes a passing acknowledgement of the objection requirements attached to relying on “legitimate interest” (LI),
pointing users towards more information about requesting an opt out — when it writes: “See here for instructions on how you can opt out of our use of your
information to train our models.”

What controversies have surrounded ChatGPT?

Recently, Discord announced that it had integrated OpenAI’s technology into its bot named Clyde where two users tricked Clyde into providing them with
instructions for making the illegal drug methamphetamine (meth) and the incendiary mixture napalm.

An Australian mayor has publicly announced he may sue OpenAI for defamation due to ChatGPT’s false claims that he had served time in prison for bribery. This
would be the first defamation lawsuit against the text-generating service.

CNET found itself in the midst of controversy after Futurism reported the publication was publishing articles under a mysterious byline completely generated by
AI.
</item 19>

<item 20>
How OpenAI's ChatGPT has changed the world in just a year (Engadget, 2023-11-30T14:00:50+00:00)
Q3: [Pushback intensifies]

More cracks in ChatGPT’s facade began to show the following month when OpenAI’s head of Trust and Safety, Dave Willner, abruptly announced his resignation days
before the company released its ChatGPT Android app. His departure came on the heels of news of an FTC investigation into the company’s potential violation of
consumer protection laws — specifically regarding the user data leak from March that inadvertently shared chat histories and payment records.

It was around this time that OpenAI’s training methods, which involve scraping the public internet for content and feeding it into massive datasets on which the
models are taught, came under fire from copyright holders and marquee authors alike. Much in the same manner that Getty Images sued Stability AI for Stable
Diffusion’s obvious leverage of copyrighted materials, stand-up comedian and author Sara Silverman brought suit against OpenAI with allegations that its “Book2”
dataset illegally included her copyrighted works.
</item 20>
=== END ITEM id=8efd051932b06058 ===
