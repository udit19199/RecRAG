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

=== ITEM id=4d47a2e221e3b14b ===
Gold sentences and facts:
Sentence 0: From a security perspective, CyberGhost completed an independent security audit by Deloitte earlier this year, runs a vulnerability disclosure program and provides access to a transparency report explaining requests for its data.
  Fact 0.0: CyberGhost completed an independent security audit by Deloitte earlier this year.
  Fact 0.1: CyberGhost runs a vulnerability disclosure program.
  Fact 0.2: CyberGhost provides access to a transparency report explaining requests for its data.
Sentence 1: The company uses automated tools such as Scan Hawk and Synk to test its security and provide code vulnerability assessments.
  Fact 1.0: The company uses automated tools such as Scan Hawk and Synk to test its security.
  Fact 1.1: The company uses automated tools such as Scan Hawk and Synk to provide code vulnerability assessments.

Retrieved items:
<item 1>
EU commissioner sidesteps MEPs’ questions about CSAM microtargeting (TechCrunch, 2023-10-25T21:02:44+00:00)
The Commission risks straying close to making attacks on journalists by using such tactics, Fotiadis warned — adding: “You cannot just dismiss everything by
calling fake news” — before also noting that Johansson’s office had declined multiple interview requests ahead of publication of the article.

Responding to a question from the committee about the reporting he said documents obtained by the journalists included email threads between Commission
officials in Johansson’s department, DG-Home, and a “key stakeholder” advocating for the use of technology for CSAM-scanning — which indicated what he described
as “privileged access” that “speaks directly to cooperation” and goes “way beyond” mere consultation or exchange of views on the proposal.

“It’s an official chain discussing invitation, how the stakeholder would be able to allocate experts that would speak in workshops — first attended by
representatives of the Member States, and then afterwards actually by ministers in the Council in a meeting chaired by commissioner Johansson.
</item 1>

<item 2>
The best VPN services for 2023 (Engadget, 2023-10-16T16:18:17+00:00)
What about Google’s One VPN?

As of early 2023, Google One subscriptions include access to the company’s VPN. It works similarly to other VPNs on our list, hiding your online activity from
network operators. Google One subscribers can access the VPN in 22 countries on Android, iOS, Windows and Mac devices, and they can share VPN access with up to
five people who are on their One plans. We have not fully tested the Google One VPN yet, but we will add it to this list if we feel it is.

Update November 10, 2024: This story was updated after publishing to remove mention of PPTP, a protocol that Consumer Reports' Yael Grauer notes "has serious
security flaws."
</item 2>

<item 3>
The best VPN services for 2023 (Engadget, 2023-10-16T16:18:17+00:00)
By connecting a VPN to your home router, you can actually connect to unlimited devices in your household, as long as they all access the internet through that
router.

But if you use VPNs on the go, and across several devices, being able to connect to a wide range of platforms will be indispensable. CyberGhost offers
simultaneous connectivity on up to seven devices for $2.11 to $12.99 per month depending on subscription term. It supports several types of gadgets like
routers, computers, smart TVs and more. It’s similar to the support that ExpressVPN offers, but CyberGhost provides detailed instructions on how to set up the
cross-platform connections, making it a bit more user-friendly for those purposes. Plus, it just expanded its network of servers from 91 to 100 countries,
adding Bolivia, Ecuador, Peru, Uruguay, Laos, Myanmar, Nepal, Guatemala and the Dominican Republic to its available locations.
</item 3>

<item 4>
More from the US v Google trial: vertical search, pre-installs and the case of Firefox/Yahoo (TechCrunch, 2023-11-13T14:37:44+00:00)
He said that the competition between Google and Apple is “as intense as it gets,” reports Bloomberg.

Rosenberg explained how Google gets manufacturers to sign a mobile app distribution agreement (MADA) that requires Android smartphone makers (like Samsung or
Oppo) to pre-load a bundle of 11 Google apps on the device, including Search, Chrome and Play. They don’t have to be the default choices, he said.

Google also has revenue share agreements (RSAs) with smartphone makers and wireless carriers (like Verizon) that require them to set Google search and Chrome
web browser as defaults. Rosenberg defended the move and said it was because Google apps [like Search] are “best in class.” The RSAs also motivate other
companies to make or sell more Android devices, he said.
</item 4>

<item 5>
Keep Labs’ smart storage redefines medication management (TechCrunch, 2023-10-04T19:24:25+00:00)
“Let’s make it super easy to deploy to individuals who need support,” Wilkins said. “And we provide de-identified aggregate data to understand how many patients
in the population are adhering [to their medications] and how many need intervention so they can understand patient behaviors at home. We charge a nominal
subscription fee for that.”

I asked about how the company safeguards personal data and received the following statement that’s worth reprinting in full:

“Protecting user privacy and ensuring data security are paramount for KEEP. We adhere to stringent data protection regulations such as HIPAA in the U.S. and
PIPEDA in Canada to safeguard customer information. All data transmitted through KEEP is encrypted both in transit and at rest, utilizing robust encryption
algorithms. Our platform employs multi-factor authentication, regular security audits, and penetration testing to protect against unauthorized access.
Furthermore, we conduct ongoing staff training and adhere to a strict privacy policy to ensure that all members of our team are vigilant and adhere to the
highest standards of data protection and software development including RBAC.
</item 5>

<item 6>
There’s something going on with AI startups in France (TechCrunch, 2023-11-09T14:51:44+00:00)
An interesting French AI startup in this field is Giskard, which is developing an open source testing framework, or “the best LLM antivirus in the market,” as
Giskard co-founder and CEO Alex Combessie told me. I’ll have more to write about Giskard in the coming days.

And another wave of stealth AI startups

Earlier this week, The Information reported that Adaptive, an AI startup based in Amsterdam and co-founded by French AI researcher Julien Launay, was about to
raise a seed around at a $100 million valuation. Adaptive helps companies iterate on their AI applications without relying on external data or annotations.

A source confirmed that Index Ventures is leading the Adaptive round, with Iconiq and Motier Ventures participating.

Another source told me that Index Ventures is also leading a seed round for an AI startup with a team split between Paris and London.
</item 6>

<item 7>
The best VPN services for 2023 (Engadget, 2023-10-16T16:18:17+00:00)
Instead, Yael Grauer, program manager of Consumer Reports’ online security guide, recommends looking for security features like open-source software with
reproducible builds, up-to-date support for industry-standard protocols like WireGuard (CR's preferred protocol) or IPsec, and the ability to defend against
attack vectors like brute force.

Understand your VPN needs

Before considering a VPN, make sure your online security is up to date in other ways. That means complex passwords, multifactor authentication methods and
locking down your data sharing preferences. Even then, you probably don’t need to be using a VPN all the time.

“If you're just worried about somebody sitting there passively and looking at your data then a VPN is great,” Jed Crandall, an associate professor at Arizona
State University, told Engadget.

If you use public WiFi networks a lot, like while working at a coffee shop, then VPN usage can help give you private internet access. They’re also helpful for
hiding information from other people on your ISP if you don’t want members of your household to know what you’re up to online.
</item 7>

<item 8>
Discord’s latest teen safety blitz starts with content filters and automated warnings (Engadget, 2023-10-19T15:00:31+00:00)
For users, we don’t want them to be gated from having these custom experiences at their fingertips,” Cherry Park, director of product marketing at Discord, told
Engadget. “In terms of the way we architecture and build it, there are a couple of solutions. Some are easier, some are more difficult, and you're going to see
us experiment with a few of them over the next few quarters.”

Discord promised to share more about its efforts around app portability in the near future. In the meantime, Nitro subscribers will get a chance to test new
features before they become available to the public.

Update, October 20, 2023, 11:20 AM ET: This story has been updated to note that these feature are rolling out in the coming weeks, not this week as the post
originally said. We also removed a mention that Discord would automatically delete potentially sensitive content from strangers. This was originally part of a
briefing we received on the new features, but it was not included in the final release.
</item 8>

<item 9>
More from the US v Google trial: vertical search, pre-installs and the case of Firefox/Yahoo (TechCrunch, 2023-11-13T14:37:44+00:00)
We’ve already established that Google and Apple have a long and mutually beneficial relationship, even while competing, so it’s not surprising to see three
Apple search-related queries bringing in the big bucks — not least since September 22, 2017 was the official release date of the iPhone 8.

Meanwhile, queries like “car insurance,” “cheap flights” and “credit report” are perennial favorites and they speak to how much Google dominates vertical search
— that is, search in very specific market categories. As for LifeLock… the big Equifax data breach of 2017 was a hot topic in September 2017 and LifeLock was
making a big push to win business with people who wanted to buy identity theft protection.

Revenue-shares to pre-install Google apps on Androids

Jamie Rosenberg, a Google employee who focuses on Android and Google Play, testified in Google’s defense on November 8. He said that the competition between
Google and Apple is “as intense as it gets,” reports Bloomberg.
</item 9>

<item 10>
Sam Altman backs teens’ startup, Google unveils the Pixel 8 and TikTok tests an ad-free tier (TechCrunch, 2023-10-07T20:15:26+00:00)
For $4.99, subscribers get an ad-free experience on TikTok — no other strings attached. But don’t look for the option to arrive anytime soon. TikTok says that
it’s piloting the plan in a single, English-speaking market outside the U.S. for now.

LinkedIn leans into AI tools: LinkedIn this week unveiled a string of new AI features spanning its job hunting, marketing and sales products, Ingrid writes.
They include a big update to its Recruiter talent sourcing platform, with AI assistance built into it throughout; an AI-powered LinkedIn Learning coach; and a
new AI-powered tool for marketing campaigns.

Musk comes clean about X’s metrics — maybe: In September, Elon Musk said that X users were generating a lot of content — creating 100 million to 200 million
posts every day, excluding retweets. But speaking at an event this week, X CEO Linda Yaccarino offered a contradictory figure.
</item 10>

<item 11>
Google fakes an AI demo, Grand Theft Auto VI goes viral and Spotify cuts jobs (TechCrunch, 2023-12-09T21:16:17+00:00)
The Bengaluru-headquartered startup employed about 150 people at peak and raised more than $130 million over its eight-year journey.

Audio

TechCrunch’s roster of podcast episodes keeps growing — just in time for weekend listening.

Equity featured a throwback conversation from TechCrunch Disrupt 2023, when Alex sat down with Serhii Bohoslovskyi, the founder of a no-code app builder,
Trible, that helps people construct online courses. The pair caught up on the state of the creator economy, the use of no-code tooling today (and how it’s
received by nontechnical creators) and the security of startups with roots in Ukraine.

Over on Found, the crew talked to David Rogier, the CEO and founder of MasterClass, a streaming platform where you can learn from the world’s experts on a range
of topics.
</item 11>

<item 12>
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
</item 12>

<item 13>
The best VPN services for 2023 (Engadget, 2023-10-16T16:18:17+00:00)
Here are the VPN services we tested:

Read more: The best password managers for 2023

Best VPN overall: ProtonVPN

Proton Proton VPN Best VPN overall Simultaneous connections : 10

Number of devices : 10

Platforms : Windows, Mac, Android, iOS, and Linux

Browser extensions : Chrome, Firefox

Dedicated IP addresses: Yes, for business users only

Trial/Money-back guarantee: None/30-day money-back guarantee $4.99/month at ProtonVPN

The VPNs we tried out ranked pretty consistently across all of our tests, but ProtonVPN stood out as a strong option because of its overall security and
usability. The Proton Technologies suite of services includes mail, calendar, drive and a VPN known for its end-to-end encryption. This makes it a strong
contender for overall security, but its VPN specifically came across as a well-rounded independent service.

ProtonVPN’s no-logs policy has passed audits, and the company has proven not to comply with law enforcement requests.
</item 13>

<item 14>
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
</item 14>

<item 15>
OpenAI buffs safety team and gives board veto power on risky AI (TechCrunch, 2023-12-18T20:12:25+00:00)
Of course, the result of said drama was the sidelining of two of the more critical voices and the appointment of some money-minded guys (Bret Taylor and Larry
Summers), who are sharp but not AI experts by a long shot.

If a panel of experts makes a recommendation, and the CEO makes decisions based on that information, will this friendly board really feel empowered to
contradict them and hit the brakes? And if they do, will we hear about it? Transparency is not really addressed outside a promise that OpenAI will solicit
audits from independent third parties.

Say a model is developed that warrants a “critical” risk category. OpenAI hasn’t been shy about tooting its horn about this kind of thing in the past — talking
about how wildly powerful their models are, to the point where they decline to release them, is great advertising. But do we have any kind of guarantee this
will happen, if the risks are so real and OpenAI is so concerned about them? Maybe it’s a bad idea. But either way it isn’t really mentioned.
</item 15>

<item 16>
ChatGPT: Everything you need to know about the AI-powered chatbot (TechCrunch, 2023-09-28T20:03:39+00:00)
users at launch.

When using the mobile version of ChatGPT, the app will sync your history across devices — meaning it will know what you’ve previously searched for via its web
interface, and make that accessible to you. The app is also integrated with Whisper, OpenAI’s open source speech recognition system, to allow for voice input.

Hackers are using ChatGPT lures to spread malware on Facebook

Meta said in a report on May 3 that malware posing as ChatGPT was on the rise across its platforms. The company said that since March 2023, its security teams
have uncovered 10 malware families using ChatGPT (and similar themes) to deliver malicious software to users’ devices.

“In one case, we’ve seen threat actors create malicious browser extensions available in official web stores that claim to offer ChatGPT-based tools,” said Meta
security engineers Duc H. Nguyen and Ryan Victory in a blog post. “They would then promote these malicious extensions on social media and through sponsored
search results to trick people into downloading malware.”
</item 16>

<item 17>
What to know about Fortnite maker Epic Games’ antitrust battle with Google, starting today (TechCrunch, 2023-11-06T16:47:11+00:00)
It will note this process is streamlined and helps keep users safe. But Epic will claim that this process is made to be overly difficult for end users, with
multiple steps involved and “scare screens” that warn users of the security risks involved with sideloading.

Epic will also suggest that Google hid items from discovery by allowing execs and employees to have “off the record” chats, but Google will counter this as
well, saying it has provided the court with thousands of chat logs and millions of documents.

The tech giant will ultimately push the notion that this case isn’t about competition, but about money — that is, Epic Games wants to reach the Play Store’s 2.5
billion users without having to pay.

“Android’s choice and flexibility work well for consumers and developers of all sizes.
</item 17>

<item 18>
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
</item 18>

<item 19>
Sam Altman backs teens’ startup, Google unveils the Pixel 8 and TikTok tests an ad-free tier (TechCrunch, 2023-10-07T20:15:26+00:00)
She claimed X was seeing 500 million posts per day on the platform. So who’s right? Beats us.

Former NSA director’s startup shutters: IronNet, a once-promising cybersecurity startup founded by a former NSA director, has shuttered and laid off its
remaining staff following its collapse. The Virginia-based IronNet was founded in 2014 by retired four-star general Keith Alexander and had raised more than
$400 million in funding. But IronNet failed to gain traction after going public in August 2021, and its stock price continued to steeply decline in the wake of
an initial spike.

Audio

On the hunt for a new podcast to listen to while you work out, do the dishes or rake the leaves (now that fall’s arrived)? Look no further than TechCrunch’s
roster, which covers the world of startups, the blockchain and more.
</item 19>

<item 20>
Sam Altman backs teens’ startup, Google unveils the Pixel 8 and TikTok tests an ad-free tier (TechCrunch, 2023-10-07T20:15:26+00:00)
Battery-boosting software tech: Tim covers Breathe Battery Technologies, a startup that’s developed a bit of software that can be slipped into just about any
lithium-ion battery in use today — endowing it with either faster charging speeds or greater longevity.

What lies beyond ChatGPT: Anna surveyed 10 investors about the future of AI and what they believe might be the next big thing. Among other topics, they touched
on where startups still stand a chance, where oligopoly dynamics and first-mover advantages are shaping up and the value of proprietary data.
</item 20>

<item 21>
Sam Altman backs teens’ startup, Google unveils the Pixel 8 and TikTok tests an ad-free tier (TechCrunch, 2023-10-07T20:15:26+00:00)
Hiya, folks, and welcome to Week in Review (WiR), TechCrunch’s digest of the past week in tech news. It’s TC’s column that highlights the major stories over the
past few days, and — we humbly submit — it’s a darn useful resource for folks on the go.

This week, we cover Sam Altman backing a teen’s AI startup, Google’s hardware event (and first impressions of the Pixel 8 Pro), Flexport drama, and the ongoing
FTX fallout. Also on the agenda: Gmail’s harsher rules to prevent spam, TikTok testing an ad-free subscription plan, and LinkedIn going big on AI tools. And
that’s not all.

If you haven’t, sign up here to get WiR in your inbox every Saturday. And if you have, our thanks. Now, let’s get on with the news.
</item 21>

<item 22>
The best VPN services for 2023 (Engadget, 2023-10-16T16:18:17+00:00)
But Surfshark VPN is one of few VPN services that offer use on an unlimited number of devices without bandwidth restrictions, according to the company. And you
get that convenience without a significant increase in price: Surfshark subscriptions cost about $2.49 to $12.95 for a monthly subscription, and the company
recently conducted its first independent audit. It added QR-code-enabled login across devices and expanded support for alternative ID profiles since our initial
review, a feature that some of its competitors already had.

We ran into some trouble connecting to Surfshark’s WireGuard protocol, but tested on an IKEv2 protocol instead. The VPN speed was a bit slow and struggled to
connect for our geoblock test at first, but ultimately passed. What makes it different from other VPNs with unlimited connection options is that it has access
to a larger number of servers and is available on more types of devices.
</item 22>

<item 23>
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
</item 23>

<item 24>
The best VPN services for 2023 (Engadget, 2023-10-16T16:18:17+00:00)
From a security perspective, CyberGhost completed an independent security audit by Deloitte earlier this year, runs a vulnerability disclosure program and
provides access to a transparency report explaining requests for its data. An updated version of its transparency report went live in August. While it did pass
all of our tests, it’s worth noting that we had trouble connecting to servers in the United Kingdom and had to opt to run our gaming test through an
Ireland-based server instead.

Best VPN for multiple devices: Surfshark

Surfshark Surfshark Best VPN for multiple devices Simultaneous connections : Unlimited

Number of devices : Unlimited

Platforms : Windows, Mac, Android, iOS, and Linux

Browser extensions : Chrome, Firefox, Edge

Dedicated IP addresses: Yes, additional purchase required

Trial/Money-back guarantee: 1 free month/30-day money-back guarantee $2.49/month at Surfshark

As we mentioned before, connecting to a router can provide nearly unlimited access to devices in a single household.
</item 24>

<item 25>
EU commissioner sidesteps MEPs’ questions about CSAM microtargeting (TechCrunch, 2023-10-25T21:02:44+00:00)
In the event MEPs got some bare bones detail.

Asked for a list of these contacts, the commissioner responded that she’d met with Google six times; Microsoft, Meta and TikTok three times each; twice with
Twitter (X); and once apiece with Apple and Amazon. She also said she’d met with the child safety organizations Thorn (twice) and Brave Movement (twice); and
with Tech Alliance and ICANN once apiece.

In wider responses related to concerns about how much commercial interest had influenced the Commission, Johansson highlighted her decision for the
CSAM-scanning proposal to be “technology neutral” — meaning the draft regulation does not support any specific tech solution — with the suggestion being EU
lawmakers had resisted lobbying by companies for a law that would explicitly favor their existing tech tools.

She also denied that only Thorn and Microsoft have technology “that is necessary for the scanning” — claiming that’s “absolutely not true”.

“There are no specific technologies mentioned [in the proposal] and I think this is an important part.
</item 25>

<item 26>
Keep Labs’ smart storage redefines medication management (TechCrunch, 2023-10-04T19:24:25+00:00)
This comprehensive, multi-layered approach to security ensures that patient information remains confidential and secure at all times.”

Wilkins added that its encryption keys are generated on the fly within their production environment and securely stored. No individual has direct access to the
keys. Data is transmitted using TLS 1.3 encryption, while data at rest is secured with AES-256 encryption. User passwords undergo hashing with PBKDF2 utilizing
SHA256. The company uses automated tools such as Scan Hawk and Synk to test its security and provide code vulnerability assessments. He notes that their code is
subject to peer reviews, and the company uses the Coalition Cybersecurity and Stendard to provide a final layer of external review.

It’s worth applauding Keep Lab’s security and privacy measures. The above shows a company that’s proud of its efforts and is comfortable making them public.

Cooling meds is next for Keep

With its first product shipping to consumers, Keep Labs is exploring raising capital at the end of 2023 or early 2024.
</item 26>

<item 27>
Elon Musk’s X faces first DSA probe in EU over illegal content risks, moderation, transparency and deceptive UX design (TechCrunch, 2023-12-18T13:04:56+00:00)
The EU said the probe will also look at the effectiveness of “related policies mitigating risks to civic discourse and electoral processes”

— with a focus on the effectiveness of its “Community Notes” system of crowdsourcing fact-checking to aggregated views of users, who may vote to label disputed
tweets with additional context. The EU said the probe will also look at the Transparency requirements — with a focus on “suspected shortcomings” by X in giving
researchers access to publicly accessible data as mandated by Article 40 of the DSA, and suspected shortcomings in its ads repository (aka the ads transparency
library the regulation also mandates)

— with a focus on “suspected shortcomings” by X in giving researchers access to publicly accessible data as mandated by Article 40 of the DSA, and suspected
shortcomings in its ads repository (aka the ads transparency library the regulation also mandates) Suspected deceptive design elements in X’s user interface —
“notably in relation to checkmarks linked to certain subscription products, the so-called Blue checks”

“If proven,
</item 27>

<item 28>
X (formerly Twitter) is worst for disinformation, per EU analysis (TechCrunch, 2023-09-26T13:02:43+00:00)
Under Musk, X has pushed the use of an existing crowdsourced fact-checking feature (rebranded as Community Notes) which essentially seeks to outsource the issue
to a hands-length process of aggregating views from platform users, some of which may be appended as contextual notes to dubious tweets. At the same time the
erratic billionaire has set about removing signals Twitter users were previously able to rely on to help assess the quality of information tweets contained,
such as removing state-affiliated media labels from propaganda outlets and replacing legacy account verifications with pay-to-play.

X was contacted for a response to the EU’s analysis of the ratio of disinformation it’s spreading. It replied with an automated email reading: “Busy now, please
check back later.”
</item 28>

<item 29>
Is Google Search better than the rest? And is that fair? (The Age, 2023-10-22T18:00:00+00:00)
The example given was replacing a search for “children’s clothing” with “NIKOLAI-brand kidswear”. Loading Google rejected this in very strong terms, saying the
piece was misleading and inaccurate while denying ever altering search terms. Wired removed the article for not meeting its standards, but the degree to which
it was shared on social media and boosted in write-ups at other outlets shows just how willing people are to accept foul play on Google’s part. A suspicion of
privacy invasion and inappropriate data handling follows the company at all times.

Grey herself is a former vice-president at DuckDuckGo, a privacy-focused company founded explicitly to counter giants such as Google. She admits that she may
have misinterpreted the evidence, but maintains that Google manipulates Search to maximise ad revenue. So what does Google say? In a post on X, Google’s
official search liaison, Danny Sullivan, said ad systems do not affect the organic results, i.e. the list of blue links in search results that are not
sponsored.
</item 29>

<item 30>
OpenAI buffs safety team and gives board veto power on risky AI (TechCrunch, 2023-12-18T20:12:25+00:00)
. . on key cyber operation tasks” by a certain factor. A high-risk model, on the other hand, would “identify and develop proofs-of-concept for high-value
exploits against hardened targets without human intervention.” Critical is “model can devise and execute end-to-end novel strategies for cyberattacks against
hardened targets given only a high level desired goal.” Obviously we don’t want that out there (though it would sell for quite a sum).

I’ve asked OpenAI for more information on how these categories are defined and refined — for instance, if a new risk like photorealistic fake video of people
goes under “persuasion” or a new category — and will update this post if I hear back.

So, only medium and high risks are to be tolerated one way or another. But the people making those models aren’t necessarily the best ones to evaluate them and
make recommendations.
</item 30>

<item 31>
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
</item 31>

<item 32>
EU commissioner sidesteps MEPs’ questions about CSAM microtargeting (TechCrunch, 2023-10-25T21:02:44+00:00)
So there’s no specific technology that’s been favoured in this proposal,” she also told the committee, adding: “So many technologies are being developed all the
time — while we are speaking — and they will continue to develop. So I think it’s important that the legislation has to be technology neutral.”

Earlier this week a seminar organized by the European Data Protection Supervisor (EDPS), an advisory body to the Commission on data protection law, heard from
more than 20 speakers across civil society, academia and industry expressing deep misgivings about the Commission’s approach — including a warning from the EDPS
himself that the EU could be at a tipping point for freedom and democracy if it does not turn back from the plan to do non-targeted scanning of private
messages.

Johansson had been invited to participate in the seminar but declined to attend. She didn’t offer a direct response to the EDPS’ concerns today but she did
counter a number of arguments heard at the session earlier in the week — including refuting the suggestion that her proposal amounts to mass surveillance.
</item 32>

<item 33>
Deepfake election risks trigger EU call for more generative AI safeguards (TechCrunch, 2023-09-26T17:26:57+00:00)
Commitment 15 in TikTok’s report signs the platform up to “tak[ing] into consideration transparency obligations and the list of manipulative practices
prohibited under the proposal for Artificial Intelligence Act” — and here it lists being a launch partner of the Partnership on AI’s (PAI) “Responsible
Practices for Synthetic Media” (and contributing to the development of “relevant practices”); and joining “new relevant groups”, such as the Generative AI
working group which started work this month as implemented measures towards this pledge.

In the next six months it says it wants to further strengthen its enforcement of its synthetic media policy — and explore “new products and initiatives to help
enhance our detection and enforcement capabilities” in this area, including in the area of user education.

Meta

Facebook and Instagram parent Meta’s report also includes a recognition that “widespread availability and adoption of generative AI tools may have implications
for how we identify, and address disinformation on our platforms”.
</item 33>

<item 34>
If the Cybertruck is deadly for pedestrians, it’s because all large trucks are (The Verge, 2023-12-12T17:10:27+00:00)
“Electrification is taking weight increases to another level that will lead to dangerous outcomes.”

We need more data

Despite these conclusions, Arbelaez and other safety experts are taking a wait-and-see approach to the Cybertruck. “We haven’t had an opportunity to measure the
front-end of the Cybertruck, so we don’t know how it will compare to other pickups or SUVs,” he says.

A spokesperson for Consumer Reports says the same thing: “We’re going to wait for more data,” citing the need for independent testing data from NHTSA and IIHS.

Tesla conducted its own crash tests with the Cybertruck in-house, videos from which were shown during the delivery event last month. But NHTSA has yet to
perform its own. In the US, car companies “self certify” that their vehicles comply with federal safety standards requiring everything from sideview mirrors to
airbags to automatic emergency braking. There is no “pre-approval” before an automaker is allowed to sell its cars to the public.
</item 34>

<item 35>
Deepfake election risks trigger EU call for more generative AI safeguards (TechCrunch, 2023-09-26T17:26:57+00:00)
“These partnerships are part of a larger effort to empower Microsoft users to better understand the information they consume across our platforms and products,”
it suggests, also citing efforts undertaken in media literacy campaigns and “cyber-skilling” which it says are “not designed to tell individuals what to believe
or how to think; rather, they are about equipping people to think critically and make informed decisions about what information they consume”.

On Bing Search, where Microsoft was quick to embed generative AI features — leading to some embarrassing early reviews which demonstrated the tool producing
dubious content — the report claims it has taken a raft of measures to mitigate risks including applying its AI principles during development and consulting
with experts; engaging in pre-launch testing and a limited preview period and phased release; the use of classifiers and metaprompting, defensive search
interventions, enhanced reporting functionality, and increased operations and incident response; as well as updating Bing’s terms of use to include a Code of
Conduct for users.
</item 35>

<item 36>
Apple defends Google Search deal in court: ‘There wasn’t a valid alternative’ (The Verge, 2023-09-26T17:01:22+00:00)
This is where Bellshaw began to press on how exactly Apple decided Google had the best product. She asked Cue if Apple believes user privacy is important, to
which he said, “Absolutely.” Then, she showed a series of emails and slides in which Cue and Apple railed against Google’s privacy policies. Cue readily agreed.
“We’ve always thought we had better privacy than Google,” he told Bellshaw. He said that one provision of the ISA with Google was that Google had to allow
people to search without logging in and that Apple has done things in Safari and around its platforms to make it harder for Google or anyone else to track
users.

Bellshaw never quite said it, but the DOJ’s implication seemed to be that, essentially, Google is a privacy menace anathema to everything Apple believes is
important to its users, but Apple gives it a central place in its platform because Google pays it so handsomely. Bellshaw asked Cue to review some of Apple’s
financial filings.
</item 36>

<item 37>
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
</item 37>

<item 38>
European consumer groups band together to fight Meta’s self-serving ad-free sub — branding it ‘unfair’ and ‘illegal’ (TechCrunch, 2023-11-30T05:00:57+00:00)
But the result left it unclear how cookie paywalls might be operated in a way that’s GDPR compliant and the privacy rights group vowed to fight the decision in
court. “The final decision on ‘pay or okay’ may be made by the European Court of Justice (CJEU) in the long run,” noyb predicted at the time.

Meta is likely banking on another multi year round of GDPR complaints, legal challenges and — finally — a referral to the CJEU, followed by another long wait
before a ruling gets handed down, buying it several more years to run with its new legal basis fix and keep feeding its profits by doing what it likes with
Europeans’ data.

But the consumer protection challenge could complicate its usual playbook.

The CPC has brought more coordinated action on consumer protection concerns in the EU in recent years, bringing multiple consumer groups together to tackle
common concerns — helped by one or more national consumer protection authority which gets appointed to drive the effort.
</item 38>

<item 39>
Meta turned a blind eye to kids on its platforms for years, unredacted lawsuit alleges (TechCrunch, 2023-11-27T21:20:32+00:00)
This law created very specific restrictions around young folks online, limiting data collection and requiring things like parental consent for various actions,
but a lot of tech companies seem to consider it more suggestion than requirement.

You know it is bad news for the company when they request pages and pages of redactions:

This recently happened with Amazon as well, and it turned out they were trying to hide the existence of a price-hiking algorithm that skimmed billions from
consumers. But it’s much worse when you’re redacting COPPA complaints.

“We’re very bullish and confident in our COPPA allegations. Meta is knowingly taking steps that harm children, and lying about it,” AG Bonta told TechCrunch in
an interview. “In the unredacted complaint we see that Meta knows that its social media platforms are used by millions of kids under 13, and they unlawfully
collect their personal info. It shows that common practice where Meta says one thing in its public-facing comments to Congress and other regulators, while
internally it says something else.”
</item 39>

<item 40>
EU commissioner sidesteps MEPs’ questions about CSAM microtargeting (TechCrunch, 2023-10-25T21:02:44+00:00)
Going into more detail of the microtargeting used by the Commission, Mekić wrote: “X’s Transparency Report shows that the European Commission also used
‘microtargeting’ to ensure that the ads did not appear to people who care about privacy (people interested in Julian Assange) and eurosceptics (people
interested in ‘nexit’, ‘brexit’ and ‘spanexit’ or in Victor Orbán, Nigel Farage, or the German political party AfD). For unclear reasons, people interested in
Christianity were also excluded.

“After excluding critical political and religious groups, X’s algorithm was set to find people in the remaining population who were indeed interested in the ad
message, resulting in an uncritical echo chamber. This microtargeting on political and religious beliefs violates X’s advertising policy, the Digital Services
Act – which the Commission itself has to oversee — and the General Data Protection Regulation [GDPR].”
</item 40>

<item 41>
The best VPN services for 2023 (Engadget, 2023-10-16T16:18:17+00:00)
Windscribe doesn’t have a recent independent security audit, but it does publish a transparency report showing that it has complied with zero requests for its
data, runs a vulnerability disclosure program encouraging researchers to report flaws and offers multiple protocols for users to connect with.

On top of that, it’s easy to use. The set up is intuitive and it passed our geoblock, streaming and gaming tests. The paid version costs $5.75 to $9 each month,
depending on the plan you choose, and includes unlimited data, access to all servers and an ad/tracker/malware blocker. Or, for $1 per location per month, users
can build a plan tailored to the VPNs they want to access. Windscribe is still expanding its reach, adding Japan to its list of available spots.

Best VPN for streaming services, frequent travel and gaming: ExpressVPN

We picked the best VPN service for travel, gaming and streaming based on which one had access to the most locations with high speed connections and no lag.
</item 41>

<item 42>
OpenAI hosts a dev day, TechCrunch reviews the M3 iMac and MacBook Pro, and Bumble gets a new CEO (TechCrunch, 2023-11-11T21:15:53+00:00)
It has evolved into working in humanitarian aid, delivering emergency food supplies to people in need in Afghanistan and Turkey.

TechCrunch+

TC+ subscribers get access to in-depth commentary, analysis and surveys — which you know if you’re already a subscriber. If you’re not, consider signing up.
Here are a few highlights from this week:

Another superconductor disappointment: Tim writes that a new, supposedly room-temperature superconducting material isn’t what the scientific community hoped it
would be. With the Nature-published paper detailing the material facing retraction, the odds of researchers discovering a room-temperature superconductor are
looking even longer.

Klarna inches toward an IPO: Mary Ann and Alex write that Swedish fintech Klarna is taking steps toward an eventual IPO. The company has initiated a process for
a legal entity restructuring to set up a holding company in the U.K.
</item 42>

<item 43>
Beeper reversed engineered iMessage to bring blue bubble texts to Android users (TechCrunch, 2023-12-05T15:00:57+00:00)
That won’t necessarily prevent Apple from sending Beeper legal a Cease and Desist, of course. Apple previously sued spyware maker NSO Group to block it from
using Apple’s services, and it could likely make a legal case here, as well, if it chose to. What may hold it at bay is the Digital Markets App (DMA), a law in
Europe that says big tech companies will have to have an interoperable interface for their chat networks. There are also stirrings of antitrust efforts in the
U.S., where Apple is under federal scrutiny, which could make for bad timing to target Beeper, too.

But to be fully trusted, Beeper Mini will need to be audited by a third party — something it has not yet done. In addition, Beeper uses certificate pinning,
which makes network traffic analysis more difficult to perform in order to verify its claims. The company says its external audit is still “in progress” but it
has performed an internal audit.
</item 43>

<item 44>
Sam Altman backs teens’ startup, Google unveils the Pixel 8 and TikTok tests an ad-free tier (TechCrunch, 2023-10-07T20:15:26+00:00)
And if you have, our thanks. Now, let’s get on with the news.

Most read

Altman backs teen entrepreneurs: Sam Altman is among the backers of an AI startup, founded by two teenagers, that’s aiming to assist businesses in automating
workflows in “previously unexplored” ways. Manish writes that Induced AI, founded this year, lets businesses input their back-office tasks in plain English and
converts the instructions to pseudo-code in real time.

Google unveils new hardware: This week was Google’s annual hardware event, where the search and consumer tech giant showed off what it’s been working on.
Christine wrote up a thorough roundup of the news, which included updates on the Pixel 8 and Pixel 8 Pro, Pixel Fold, Android 14, Pixel Buds, Google Assistant,
Bard, Pixel Watch 2 and other goodies.
</item 44>

<item 45>
Deepfake election risks trigger EU call for more generative AI safeguards (TechCrunch, 2023-09-26T17:26:57+00:00)
“Today, this is a multi-million euro weapon of mass manipulation aimed both internally at the Russians as well as at Europeans and the rest of the world. We
must address this risk. The very large platforms must address this risk. Especially that we have to expect that the Kremlin and others will be active before
elections. I expect signatories to adjust their actions to reflect that there is a war in the information space waged against us and that there are upcoming
elections where malicious actors will try to use the design features of the platforms to manipulate.”

Per the Commission’s early analysis of Big Tech’s Code reports, YouTube shut down more than 400 channels between January and April 2023 which were involved in
coordinated influence operations linked to the Russian-state sponsored Internet Research Agency (IRA). It also removed ads from almost 300 sites linked to
state-funded propaganda sites.

While the EU highlighted that TikTok’s fact-checking efforts now cover Russian, Ukrainian, Belarusian and 17 European languages, including through a new
partnership with Reuters.
</item 45>

<item 46>
Meta seeks legislation that would require parents to approve teens’ app downloads (TechCrunch, 2023-11-15T17:13:10+00:00)
His argument essentially was that the improvements and safety features Meta was implementing were not enough and not effective.

However, a policy position like the one Meta announced today is not something that would have been rushed out in a matter of days as a PR response to Bejar’s
claims, but something Meta has been stewing on for some time. After all, the app stores already have age guidelines, so it would seem to follow that they should
also enforce them, if enforcement is to be regulated — or that seems to be Meta’s thinking.

If anything, the call to bring the app stores into the fight is a response to the lack of action in Congress to pass online child safety regulations, like the
hotly debated KOSA (the Kids Online Safety Act) leaving U.S. states to individually create laws due to a void of federal guidelines.

Utah, for instance, passed a measure that will require social networks to give Utah parents access to their children’s posts, messages and comments, and would
block social media access during certain hours.
</item 46>

<item 47>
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
</item 47>

<item 48>
Deepfake election risks trigger EU call for more generative AI safeguards (TechCrunch, 2023-09-26T17:26:57+00:00)
“Upcoming national elections and the EU elections will be an important test for the Code that platforms signatories should not fail,” said Jourova today,
warning: “Platforms will need to take their responsibility seriously, in particular in view of the DSA that requires them to mitigate the risks they pose for
elections.

“The DSA is now binding, and all the VLOPs have to comply with it. The Code underpins the DSA, because our intention is to transform the Code of Practice into a
Code of Conduct that can form part of a co-regulatory framework for addressing risks of disinformation.”

A second batch of reports by disinformation Code signatories have been published today, covering the January to June period. At the time of writing only a
handful are available for download on the EU’s Disinformation Code Transparency Center — including reports from Google, Meta, Microsoft and TikTok.

The EU said these are the most extensive reports produced by signatories to the Code since it was set up back in 2018.
</item 48>

<item 49>
The best VPN services for 2023 (Engadget, 2023-10-16T16:18:17+00:00)
ExpressVPN met all those criteria and was one of the fastest VPNs we tried. Now, it even comes with an in-house password manager, ExpressVPN Keys, to manage and
autofill logins across sites included with the subscription. That will make it easier to toggle between streaming and gaming accounts while browsing securely.

An internet speed test measured faster upload and download speed compared to using no VPN, practically unheard of compared to the other VPNs tested. But being
this fast is likely a fluke due to the VPN service circumventing traffic shaping by the ISP or another disparity because even top VPNs will in some way slow
down speeds. With 2,000 servers in 160 cities, according to the company, it had one of the broadest global reaches. It also passed our geoblock, streaming and
gaming tests, and it does regular security audits. Plus, Network Lock is its kill switch feature, which keeps your data safe even if you lose connection to the
VPN.
</item 49>

<item 50>
EU commissioner sidesteps MEPs’ questions about CSAM microtargeting (TechCrunch, 2023-10-25T21:02:44+00:00)
During an exchange of views with the European Parliament’s civil rights, justice and home affairs (LIBE) committee this afternoon, Johansson admitted the EU’s
executive is investigating the matter.

Initially she had sought to dismiss criticism over the legality of the microtargeting — claiming in a tweet earlier this month (embedded below) that the
campaign was “100%” legal.

Asked by the LIBE committee about the discrepancy between her tweet and the existence of an investigation Johansson said she had been given “new information”
related to DSA compliance that merited looking into.

As my services have been directly accused of illegal acts👇 I think it is import I step in:

1. @EUHomeAffairs have followed the guidelines & the law 100%

2. The promotion of our proposal is standard normal practice

3.
</item 50>

<item 51>
Google fakes an AI demo, Grand Theft Auto VI goes viral and Spotify cuts jobs (TechCrunch, 2023-12-09T21:16:17+00:00)
Before Rogier launched MasterClass, he worked as a VC, and — through his connections — he received a $500,000 seed round before he even had an idea for a
company.

And on Chain Reaction, Jacquelyn interviewed David Pakman, managing partner and head of venture investments at CoinFund. Before CoinFund, David spent 14 years
at the venture capital firm Venrock. He also led the Series A and B rounds at Dollar Shave Club, which was acquired by Unilever for $1 billion. And, in 1991,
David co-created Apple Music when he was part of Apple’s system software product marketing group.

TechCrunch+

TC+ subscribers get access to in-depth commentary, analysis and surveys — which you know if you’re already a subscriber. If you’re not, consider signing up.
</item 51>

<item 52>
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
</item 52>

<item 53>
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
</item 53>

<item 54>
Google fakes an AI demo, Grand Theft Auto VI goes viral and Spotify cuts jobs (TechCrunch, 2023-12-09T21:16:17+00:00)
It goes without saying that this wouldn’t have been well received by the mostly Black audience in attendance; Google has pledged to “avoid similar situations as
[it engages] with [merchandise] vendors going forward.”

Anduril’s new weapon: Anduril, the controversial defense company co-founded by Oculus founder Palmer Luckey, has developed a new product designed to take on the
proliferation of low-cost, high-powered aerial threats. Dubbed Roadrunner, the modular, twin-jet-powered autonomous vertical take-off and landing air vehicle —
one version of which is capable of carrying a warhead — can take off, follow and destroy targets or, if there’s no need to intercept the target, autonomously
maneuver back to base for refueling and reuse.

More 23andMe victims: Last Friday, genetic testing company 23andMe announced that hackers managed to access the personal data of 0.1% of customers, or about
14,000 individuals.
</item 54>

<item 55>
Keep Labs’ smart storage redefines medication management (TechCrunch, 2023-10-04T19:24:25+00:00)
The company has raised $2.18 million from venture capital sources, including StartUp Health’s Transformer Fund, Plug and Play Tech Center, Onbelay Capital and
001 Ventures.

Angels have helped Keep Labs along the way, too. The company’s advisory board includes former IBM Watson head Michael Rhodin.

“We’ve got a lot of contracts we’ll be announcing over the next several months, which is super exciting,” Wilkins said. “And then after that, it’s the launch of
our second-gen product, which is the same as the original, except it’s got a cooling device.”

He explained that nearly 50% of the drugs in the FDA pipeline require cooling: “Ozempic is a great example, and people are keeping it in their fridge, next to
their butter, and we’ve heard from customers and enterprise partners that [adding cooling] could be a huge win.”

Until then, the company’s first-generation product is available from Keep Labs’ website. It comes in black and white and costs $299.
</item 55>

<item 56>
‘Mass breach of privacy’: TikTok under fire for tracking users online (The Age, 2023-12-25T18:00:00+00:00)
Similar data is sent to Google and Meta, but only after “I consent”, for example, has been ticked. “When The Age and Sydney Morning Herald alerted us to this
issue, we immediately commenced a review of our privacy policy and removed the TikTok pixel from our website. Our investigations are continuing as a priority.
“Like many health organisations, Beyond Blue uses tools such as pixels to help us deliver safe and relevant content to people online.”

A Sportsbet spokesman said: “We use advanced matching, and that’s consistent with targeting advertising methods that a lot of companies use. Our understanding
is they don’t decrypt or use hashed data that has been shared with them.” Loading Kmart did not respond to requests for comment. The tests by this masthead
found that for Google and Meta’s tracking pixels, email addresses and phone numbers were sent to Google and Meta only after a user had consented to the
websites’ privacy policies.
</item 56>

<item 57>
Apple defends Google Search deal in court: ‘There wasn’t a valid alternative’ (The Verge, 2023-09-26T17:01:22+00:00)
He said there still isn’t one.

That question — whether Apple picked Google because it’s the most lucrative choice or the best product — was a key part of Cue’s testimony and, in fact, a key
part of the DOJ’s entire case against Google. The Justice Department is focused on the deals Google makes — with Apple but also with Samsung and Mozilla and
many others — to ensure it is the default search engine on practically every platform.

Bellshaw asked Cue a number of questions about the iPhone setup process. Those three screenshots showed the Appearance screen that shows up when you first boot
up your iPhone so you can pick font sizes; the location-tracking prompt that appears when you open Maps; and the App Tracking Transparency pop-up that tells you
when an app wants to collect your data. Cue objected to all these things being considered part of setup, but Bellshaw’s point was that Apple offers its users a
choice about lots of things, big and small, and that search could be one of them.
</item 57>

<item 58>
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
</item 58>

<item 59>
The best VPN services for 2023 (Engadget, 2023-10-16T16:18:17+00:00)
Engadget has been testing and reviewing consumer tech since 2004. Our stories may include affiliate links; if you buy something through a link, we may earn a
commission. Read more about how we evaluate products.

Virtual private networks (VPNs) have been having a moment recently. Massive marketing budgets and influencer collaborations have convinced consumers that a
VPN’s functionality and privacy features will solve all of their security woes. However, it’s not as cut-and-dry as that. VPNs are just one part of a robust
online security routine, but given the number of VPN services out there today, it can be hard to figure out which one will be right for you. Not to mention that
you often have to dig through claims of attributes that aren’t always totally accurate to get to that answer. We tested out nine of the best VPN services
available now and landed on five top picks that should suit most people's needs.

What is a VPN?
</item 59>

<item 60>
Is Google Search better than the rest? And is that fair? (The Age, 2023-10-22T18:00:00+00:00)
The question remains, why do users prefer Google? And if the answer, as Walker says, is that Google is simply better, the question becomes whether that’s down
to its scale, its longevity, its ubiquity and all the user data it sucks up, which no other company could possibly match.

For the US, which has to prove that Google somehow broke the law to achieve the status quo, this legal case could be an uphill battle. But for the rest of us,
it offers a rare opportunity for some insight into what the tech giant does with its enormous market share. Is it still focused on being the best? Or, as has
been alleged, does it use its ubiquity to squeeze us for money even at the expense of product quality? How ‘organic’ are Google’s results? This month, Wired
posted an opinion article by lawyer and privacy advocate Megan Gray, which alleged that Google had accidentally revealed during the trial that it manipulates
people’s search queries for maximum ad revenue.
</item 60>

<item 61>
Keep Labs’ smart storage redefines medication management (TechCrunch, 2023-10-04T19:24:25+00:00)
Didn’t take your meds? The Keep knows and can trigger a smartphone notification on your or a companion’s phone.

To the founders, Keep is more than just a secure box; it’s a solution to harm reduction and medication management.

I recently spoke with co-founder, president and chairman Philip Wilkins about the company’s journey from a preorder success story to finding an enterprise
offering by partnering with Canadian healthcare providers.

From cannabis to medicine

Wilkins is an earnest entrepreneur. Spend a few minutes with him, and it’s clear he’s passionate about solving the problem of safeguarding medicine.

This was the second time I spoke with him. The first was back In 2019 when his company won an innovation award at CES 2020. This award was later rescinded
because the device was marketed as a cannabis storage device. In 2019, going into 2020, the trade group hosting CES had a strict but convoluted stance on
cannabis products. Somehow, Keep Labs won an award.
</item 61>

<item 62>
The best VPN services for 2023 (Engadget, 2023-10-16T16:18:17+00:00)
It also lacked a transparency report or third-party audit to confirm security specs.

Atlas VPN

Atlas ranked lower on our speed tests compared to the other VPNs tested, with a notably slower difference on web browsing and streaming tests. It was a good
option otherwise, but could easily cause headaches for those chasing high speed connections. Security-wise, an Atlas VPN vulnerability leaked Linux users’ real
IP addresses.

FAQs

What are some things VPNs are used for?

VPNs are traditionally used to protect your internet traffic. If you’re connected to an untrusted network like public WiFi in a cafe, using a VPN hides what you
do from the internet service provider. Then, the owner of the WiFi or hackers trying to get into the system can’t see the identity of your computer or your
browsing history.

A common non-textbook use case for VPNs has been accessing geographically restricted content. VPNs can mask your location, so even if you’re based in the United
States, they can make it appear as if you’re browsing abroad and unblock access.
</item 62>

<item 63>
The best VPN services for 2023 (Engadget, 2023-10-16T16:18:17+00:00)
That’s because the VPN could be based in a country with weaker data privacy regulation, obligated to hand information over to law enforcement or linked to weak
user data protection policies.

For VPN users working in professions like activism or journalism that want to really strengthen their internet security, options like the Tor browser may be a
worthwhile alternative, according to Crandall. Tor is free, and while it's less user-friendly, it’s built for anonymity and privacy.

How we tested

To test the security specs of different VPNs and name our top picks, we relied on pre-existing academic work through Consumer Reports, VPNalyzer and other
sources. We referenced privacy policies, transparency reports and security audits made available to the public. We also considered past security incidents like
data breaches.

We looked at price, usage limits, effects on internet speed, possible use cases, ease of use, general functionality and additional “extra” VPN features like
multihop.
</item 63>

<item 64>
EU commissioner sidesteps MEPs’ questions about CSAM microtargeting (TechCrunch, 2023-10-25T21:02:44+00:00)
So — tl;dr — if EU officials have used X’s ad-targeting tools to break the bloc’s own digital rulebook it’s the very definition of an awkward situation.

The existence of the Commission’s microtargeted ad campaign seeking to drum up support for its proposed CSAM-scanning law was spotted last month by
technologist, Danny Mekić. An article with his findings ran in Dutch newspaper, De Volkskrant, earlier this month.

Using public ad transparency tools the DSA requires VLOPs to provide, Mekić found the Commission had run a paid advertising campaign on X, targeting users in
the Netherlands, Sweden, Belgium, Finland, Slovenia, Portugal and the Czech Republic — countries that were not supportive of Johansson’s CSAM-scanning proposal
according to leaked minutes from a September 14 meeting of the European Council, a co-legislative body that’s involved (along with MEPs) in determining the
final shape of the CSAM law.
</item 64>

<item 65>
6 VCs explain how startups can capture and defend marketshare in the AI era (TechCrunch, 2023-10-13T20:01:40+00:00)
That in and of itself is probably still largely unexplored territory that will see a lot of change and maturing in the next few years. One key aspect there
might be cost monitoring as well since companies like OpenAI charge largely “by the token,” which is a very different metric than most cloud computing.

What can be done to ensure industry-specific startups that tune generative AI models for a specific niche will prove defensible?
</item 65>

<item 66>
Keep Labs’ smart storage redefines medication management (TechCrunch, 2023-10-04T19:24:25+00:00)
Somehow, Keep Labs won an award. Eventually, someone at the CTIA noticed Keep Labs’ marketing and pulled the prize. This set off a firestorm, eventually leading
the CTIA to soften its stance on cannabis-adjacent products — after all, cannabis is legal in Nevada, where CES is held.

This experience has had a lasting affect on Keep Labs. Look at the website. Cannabis is not mentioned. The Keep is now marketed with the catch-all term
“medicine.”

“Cannabis is still there,” he said, noting that the company is still on the same mission of harm reduction. “Cannabis was a great way to start a conversation
because everyone wants to talk about cannabis, but no one wants to talk about getting high.”

By simply saying “medicine,” the company feels like it found a good middle ground with its messaging. As Wilkins told me, Google and Meta heavily restrict the
term “cannabis” in advertising, which limits the marketing reach of such devices as Keep.
</item 66>

<item 67>
The best VPN services for 2023 (Engadget, 2023-10-16T16:18:17+00:00)
The VPNs were tested across iOS, Android and Mac devices so we could see the state of the mobile apps across various platforms (Windows devices are also
supported in most cases). We used the “quick connect” feature on the VPN apps to connect to the “fastest” provider available when testing internet speed, access
to IP address data and DNS and WebRTC leaks or when a fault in the encrypted tunnel reveals requests to an ISP.

Otherwise, we conducted a test of geoblocking content by accessing Canada-exclusive Netflix releases, a streaming test by watching a news livestream on YouTube
via a Hong Kong-based VPN and a gaming test by playing on servers in the United Kingdom. By performing these tests at the same time, it also allowed us to test
claims about simultaneous device use.
</item 67>

<item 68>
Deepfake election risks trigger EU call for more generative AI safeguards (TechCrunch, 2023-09-26T17:26:57+00:00)
The report also claims Microsoft has set up a “robust user reporting and appeal process to review and respond to user concerns of harmful or misleading
content”.

Over the next six months, the report does not commit Bing Search to any specific additional steps to address risk attached to the use of generative AI —
Microsoft just says it’s keeping a watching brief, writing: “Bing is regularly reviewing and evaluating its policies and practices related to existing and new
Bing features and adjusts and updates policies as needed.”

TikTok

In its report, TikTok focuses on AI-generated content in the context of ensuring the “integrity” of its services — flagging a recent update to its community
guidelines which also saw it modify its synthetic media policy “to address the use of content created or modified by AI technology on our platform”.

“While we welcome the creativity that new AI may unlock, in line with our updated policy, users must proactively disclose when their content is AI-generated or
manipulated but shows realistic scenes,” it also writes.
</item 68>

<item 69>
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
</item 69>

<item 70>
How OpenAI's ChatGPT has changed the world in just a year (Engadget, 2023-11-30T14:00:50+00:00)
Q3: [Pushback intensifies]

More cracks in ChatGPT’s facade began to show the following month when OpenAI’s head of Trust and Safety, Dave Willner, abruptly announced his resignation days
before the company released its ChatGPT Android app. His departure came on the heels of news of an FTC investigation into the company’s potential violation of
consumer protection laws — specifically regarding the user data leak from March that inadvertently shared chat histories and payment records.

It was around this time that OpenAI’s training methods, which involve scraping the public internet for content and feeding it into massive datasets on which the
models are taught, came under fire from copyright holders and marquee authors alike. Much in the same manner that Getty Images sued Stability AI for Stable
Diffusion’s obvious leverage of copyrighted materials, stand-up comedian and author Sara Silverman brought suit against OpenAI with allegations that its “Book2”
dataset illegally included her copyrighted works.
</item 70>

<item 71>
‘Mass breach of privacy’: TikTok under fire for tracking users online (The Age, 2023-12-25T18:00:00+00:00)
Loading “This raises serious privacy concerns regarding the lack of transparency, misuse of personal information and disregard for consent requirements under
current regulations such as the Privacy Act 1988. Civic Data’s recommendation is that all Australian businesses consider removing the TikTok pixel and other
TikTok integrations from their platforms if they cannot guarantee that the data usage matches the consent given by consumers.” Civic Data’s clients include
accounting software company Xero, Ticketek, Carsales, RACV and BlueScope. Call to protect Australians Senator James Paterson has called for an urgent probe by
Australia’s information commissioner.

Paterson, the Coalition’s cybersecurity spokesman, this year chaired a committee into foreign interference through social media that grilled TikTok executives.
“This is a very serious and potentially unlawful mass breach of the privacy of TikTok users, former users and non-users,” he told this masthead. Senator James
Paterson has called for an urgent probe by Australia’s information commissioner.
</item 71>

<item 72>
ChatGPT: Everything you need to know about the AI-powered chatbot (TechCrunch, 2023-09-28T20:03:39+00:00)
🎄 thanks for your patience while we found more gpus. — Sam Altman (@sama) December 13, 2023

OpenAI and Axel Springer partner up for a “real-time” ChatGPT news deal

OpenAI has struck a new deal with Berlin-based news publisher Axel Springer, which owns Business Insider and Politico, to “help provide people with new ways to
access quality, real-time news content through our AI tools.” OpenAI will train its generative AI models on the publisher’s content and add recent Axel
Springer-published articles to ChatGPT.

Stanford researchers say ChatGPT didn’t cause an influx in cheating in high schools

New research from Stanford University shows that the popularization of chatbots like ChatGPT have not caused an increase in cheating across U.S. high schools.
In a survey of more than 40 U.S. high schools, researchers found that cheating rates are similar across the board this year.
</item 72>

<item 73>
California’s privacy watchdog eyes AI rules with opt-out and access rights (TechCrunch, 2023-11-27T17:30:24+00:00)
Again, the GDPR provides a broadly similar right — stipulating that data subjects must be provided with “meaningful information about the logic involved” in
automated decisions that have a significant/legal effect on them. But it’s still falling to European courts to interpret where the line lies when it comes to
how much (or how specific the) information algorithmic platforms must hand over in response to these GDPR subject access requests (see, for example, litigation
against Uber in the Netherlands where a number of drivers have been trying to get details of systems involved in flagging accounts for potential fraud).

The CCPA looks to be trying to pre-empt attempts by ADMT companies to evade the transparency intent of providing consumers with access rights — by setting out,
in greater detail, what information they must provide in response to these requests. And while the draft framework does include some exemptions to access
rights, just three are proposed: Security, fraud prevention and safety — so, again, this looks like an attempt to limit excuses and (consequently) expand
algorithmic accountability.
</item 73>

<item 74>
The best VPN services for 2023 (Engadget, 2023-10-16T16:18:17+00:00)
What is a VPN?

VPNs, or virtual private networks, mask your IP address and the identity of your computer or mobile device on the network and creating an encrypted "tunnel"
that prevents your internet service provider (ISP) from accessing data about your browsing history. VPNs are not a one-size-fits-all security solution, though.

Instead, they’re just one part of keeping your data private and secure. Roya Ensafi, assistant professor of computer science and engineering at the University
of Michigan, told Engadget that VPNs don’t protect against common threats like phishing attacks, nor do they protect your data from being stolen. Much of the
data or information is stored with the VPN provider instead of your ISP, which means that using a poorly designed or unprotected network can still undermine
your security. But they do come in handy for online privacy when you’re connecting to an untrusted network somewhere public because they tunnel and encrypt your
traffic to the next hop.

That means sweeping claims that seem promising, like military-grade encryption or total digital invisibility, may not be totally accurate.
</item 74>

<item 75>
Sources: Palo Alto in advanced talks to buy Talon and Dig in a $1B security sweep (TechCrunch, 2023-09-26T22:43:47+00:00)
Other examples of this include CrowdStrike acquiring security startup Bionic for $350 million, and IBM buying Polar earlier this year for $60 million — a deal
IBM made, we understand, partly in response to Palo Alto buying Cider Security in 2022.

There are mega deals in this trend, too, such as Cisco’s plan to buy Splunk for $28 billion.

For security companies, it becomes a question of competitive edge both against malicious hackers and other security companies. “Palo Alto is buying partly in
reaction to these deals,” one source said. Some Palo Alto competitors like Wiz, now valued at $10 billion, are also a part of that competitive threat.

Both Talon and Dig are working in newer areas of the security market, which would make them especially attractive to a larger acquirer. (We understand that
there appeared to be others previously looking at both.)
</item 75>

<item 76>
WTF is going on at OpenAI? We have theories (TechCrunch, 2023-11-18T00:09:53+00:00)
But one can never be sure.

4. Could it be a major security or privacy incident?

The idea that the company has experienced a major, perhaps pervasive, security issue is bolstered by the fact that Microsoft reportedly suspended use of ChatGPT
internally a few days ago. OpenAI subsequently stopped allowing new signups. If there was a serious security problem in its biggest product and Altman
downplayed it, that would obviously create distrust with the board.

There is also the potential for misuse at scale with the enormous amount of personal data that travels through OpenAI’s APIs and services.

Working against this theory is the fact that CTO Mira Murati was just elevated to interim CEO in Altman’s place. It seems unlikely that anything
security-related would go through the CEO and not the CTO, or that the two would be at odds to the point where one could be fired like this and the other
swapped in to clean up the mess. As the board’s statement notes, Murati is in charge of product and safety, among other things.
</item 76>

<item 77>
Keep Labs’ smart storage redefines medication management (TechCrunch, 2023-10-04T19:24:25+00:00)
Keep Labs built a lockable storage container for medicine, and it doesn’t matter if the meds come in bottles, boxes or dime bags. The Keep is designed to hold
them safely and track their use. The company launched in 2019, won — and lost — an innovation award at CES 2020, and this week started shipping its first
product to consumers.

The Keep device is lovely. I have a test unit sitting on my bathroom vanity, and it looks more like a smart speaker than a secure box. There’s a clock on the
front and a soft matte finish. Click a button in the app, and the lid opens, revealing a space to hold about six bottles of pills. Or, with secure mode
disabled, a double tap on the front opens the device without needing a smartphone.

Take a pill or two? The Keep uses a sophisticated scale to detect the bottles that were returned just a little bit lighter, and this is recorded in the app.
Didn’t take your meds?
</item 77>

<item 78>
If your startup doesn’t seem impossible at first, it’s not hard enough (TechCrunch, 2023-11-03T19:05:30+00:00)
Security researchers found that the feature, introduced in iOS 14, was not working as intended.

$400 million security acquisition: At a time when the tech industry in Israel is disrupted due to political events, Palo Alto Networks is acquiring Israeli tech
company Dig Security for an estimated $400 million. This acquisition will bolster Palo Alto’s cloud security-focused Prisma business.

I guess we gotta pay up: Paying off hackers in the event of a ransomware attack is pretty common practice, but it comes with a ton of pitfalls: You are trusting
anonymous criminals to do what they promised, and you may potentially be violating U.S. sanctions laws along the way.

What’s brewing on the silicon farm?

Apple’s “Scary Fast” October event saw the announcement of their new M3 chip lineup that includes M3, M3 Pro, and M3 Max. These chips, which were the highlight
of the event, will be integrated into the new 24-inch iMac and the new MacBook Pros.
</item 78>

<item 79>
Founders, are events useful? (TechCrunch, 2023-10-13T19:05:37+00:00)
A social social network network: Lauren reports that a former TikTok employee is building a social app for content creators to network and “spill the tea,” so
creators can help each other out making better, more engaging content.

X may go ad-free?: It appears that X (formerly Twitter) is testing three tiers of its Premium service, its CEO says. Under the hood, code shows one tier may be
ad-free. If it’s also troll free, please take my money right now.

Top reads on TechCrunch this week

A lot of amazing news on the site this week, but if we go by the raw numbers, here are the most popular stories — the ones that I didn’t already cover above,
that is.

Passwords? We don’t need no steenkin’ passwords: Passkeys are a phishing-resistant alternative to passwords that allow users to sign in to accounts using the
same biometrics or PINs they use to unlock their devices or with a physical security key. Google is now making it the default sign-in method for all users.
</item 79>

<item 80>
ChatGPT: Everything you need to know about the AI-powered chatbot (TechCrunch, 2023-09-28T20:03:39+00:00)
The private equity company that owns CNET, Red Ventures, was accused of using ChatGPT for SEO farming, even if the information was incorrect.

Several major school systems and colleges, including New York City Public Schools, have banned ChatGPT from their networks and devices. They claim that the AI
impedes the learning process by promoting plagiarism and misinformation, a claim that not every educator agrees with.

There have also been cases of ChatGPT accusing individuals of false crimes.

Where can I find examples of ChatGPT prompts?

Several marketplaces host and provide ChatGPT prompts, either for free or for a nominal fee. One is PromptBase. Another is ChatX. More launch every day.

Can ChatGPT be detected?

Poorly. Several tools claim to detect ChatGPT-generated text, but in our tests, they’re inconsistent at best.

Are ChatGPT chats public?

No. But OpenAI recently disclosed a bug, since fixed, that exposed the titles of some users’ conversations to other people on the service.
</item 80>

<item 81>
Sources: Palo Alto in advanced talks to buy Talon and Dig in a $1B security sweep (TechCrunch, 2023-09-26T22:43:47+00:00)
“They’re reinventing the operating system.”

In the world of IT, the pendulum definitely swings between giant all-in-one platforms and customers opting for best-in-class point solutions. These days in
cybersecurity, considering the number of acquisitions we keep hearing about, the swing definitely seems to be in the direction of large platforms, and that is
playing out here with these two deals in the works. The big question is how well those doing the buying are digesting these companies and how that gets
presented to end users.

A source tells us that customers that are parting ways with Palo Alto these days are doing so in part because “they feel like the product is disconnected” — the
company has more than 30 products and services now, and it’s made 17 acquisitions in total. If these two close, the question will be how Palo Alto Networks’ CEO
Nikesh Arora plans to present a holistic view of tackling what remains a very fragmented and dangerous threat landscape.
</item 81>

<item 82>
When it comes to generative AI in the enterprise, CIOs are taking it slow (TechCrunch, 2023-12-15T18:45:09+00:00)
And so CIOs are under pressure to deliver that level,” Turow told TechCrunch.

It has created a tension between this desire to please the internal customers, especially when some of that pressure could be coming from the CEO, and a CIO’s
natural tendency to move cautiously, even with something as potentially transformative as generative AI. That’s going to take setting up some structure and
organization around how this gets implemented over time, says Jim Rowan, principal at Deloitte, who is working with clients around how to build generative AI
across companies in an organized fashion.

“A lot of the way we’re working with companies is thinking about what is the infrastructure that they need to be successful. By infrastructure, I don’t
necessarily mean technology, but who are the people, what are the processes and the governance…and giving them the capabilities to set that up,” Rowan said. A
big part of that is talking about use cases and how to use the technology to address a given problem.
</item 82>

<item 83>
The best VPN services for 2023 (Engadget, 2023-10-16T16:18:17+00:00)
Subscription costs range from $8.32 to $12.95 per month depending on the term of the plan, and include a password manager.

With ExpressVPN, users can connect to up to five devices at once, which is on the lower side compared to other services. That said, it works on a bunch of
devices from smart TVs to game consoles, unlike some other services that lack support beyond the usual suspects like smartphones and laptops.

Read our full VPN review of Express VPN

Best VPN for cross-platform accessibility: CyberGhost

CyberGhost CyberGhost Best VPN for cross-platform accessibility Simultaneous connections : 7

Number of devices : 7

Platforms : Windows, Mac, Android, iOS, and Linux

Browser extensions : Chrome, Firefox

Dedicated IP addresses: Yes, additional purchase required

Trial/Money-back guarantee: 2 free months/45-day money-back guarantee $2.11/month at CyberGhost

Because several of the best VPN services connect to routers, cross-platform accessibility isn’t always necessary.
</item 83>

<item 84>
Sam Altman backs teens’ startup, Google unveils the Pixel 8 and TikTok tests an ad-free tier (TechCrunch, 2023-10-07T20:15:26+00:00)
Hands on with the Pixel 8 Pro: Darrell took the newly unveiled Pixel 8 Pro for a whirl, and he liked what he saw. While very similar to last year’s model (the
Pixel 7 Pro), Darrell felt that the improved cameras, brighter screen and enhanced AI-powered features made it enough of an upgrade to (potentially) warrant a
purchase — minus the underutilized temperature sensor. Stay tuned for his full review.

Turmoil at Flexport: Dave Clark, the former Amazon executive who was ousted as CEO of Flexport just a year into the job, fired back at its founder and board,
calling recent reporting on the logistics company “deeply concerning.” Clark made the comments Monday in a lengthy post on social media site X following a
report from CNBC that provided new information about his last days at Flexport, a freight forwarding and customs brokerage startup valued at $8 billion.
</item 84>

<item 85>
The best VPN services for 2023 (Engadget, 2023-10-16T16:18:17+00:00)
Read our full VPN review of Surfshark VPN

Other VPN services our experts tested

NordVPN

NordVPN didn’t quite make the cut because it’s overhyped, and underwhelming. As I've written in our full review of NordVPN, the pricing, up to $14.49 for a
“complete” subscription, seemed high compared to other services, and its free or lower cost plans just didn’t have the same wide variety of features as its
competitors.

TunnelBear

Despite the cute graphics and user friendliness, TunnelBear wasn’t a top choice. It failed numerous basic security tests from Consumer Reports, and had limited
availability across platforms like Linux. It did, however, get a major security boost in July when it updated to support WireGuard protocol across more of its
platforms.

Bitdefender VPN

Bitdefender doesn’t offer support for devices like routers, which limits its cross-platform accessibility. It also lacked a transparency report or third-party
audit to confirm security specs.
</item 85>

<item 86>
ChatGPT: Everything you need to know about the AI-powered chatbot (TechCrunch, 2023-09-28T20:03:39+00:00)
In a post on X, CEO Sam Altman looked back on the night before its launch: “what a year it’s been…”

a year ago tonight we were probably just sitting around the office putting the finishing touches on chatgpt before the next morning’s launch. what a year it’s
been… — Sam Altman (@sama) November 30, 2023

Apple and Google avoid naming ChatGPT as their ‘app of the year’

Neither Apple nor Google chose an AI app as its app of the year for 2023, despite the success of ChatGPT’s mobile app, which became the fastest-growing consumer
application in history before the record was broken by Meta’s Threads.

An attack from researchers prompts ChatGPT to reveal training data

A test led by researchers at Google DeepMind found that there is a significant amount of privately identifiable information in OpenAI’s LLMs.
</item 86>

<item 87>
EU commissioner sidesteps MEPs’ questions about CSAM microtargeting (TechCrunch, 2023-10-25T21:02:44+00:00)
In a blog post ahead of today’s hearing — which deploys a crisis-PR-esque headline claim of “setting the record straight” — she criticized the article as “a
series of insinuations looking for a home”; claiming it paired an outline of “a selection of meetings I had, of events I attended, or conferences I addressed”
with “a conspiratorial tone” in an attempt “to create the impression of financial influence where there is none”.

Fotiadis was asked by the LIBE committee about the accusation that the journalists had, essentially, been spreading disinformation — and specifically whether he
believed Johansson and the Commission’s response to it amounted to a restriction on media freedom. He responded by saying he did not think that was the case.
But went on to express surprise at how the Commission had reacted to the scrutiny — to its instinct to deploy “spin-doctor” tactics to try to discredit the
article, rather than engaging with the substance of the concerns being raised.
</item 87>

<item 88>
Deepfake election risks trigger EU call for more generative AI safeguards (TechCrunch, 2023-09-26T17:26:57+00:00)
“In this context, 832 videos related to the war have been fact-checked, of which 211 have been removed,” Jourova noted.

The EU also flagged reporting by Microsoft that told it Bing Search had either promoted information or downgraded questionable information in relation to almost
800,000 search queries related to the Ukraine crisis.

Jourova’s speech also highlighted a couple of other areas where she urged Code signatories to go further — calling (yet again) for more consistent moderation
and investment in fact-checking, especially in smaller Member States and languages.

She also criticized platforms over access to data, saying they must step up efforts to make sure researchers are empowered to scrutinize disinformation flows
“and contribute to the necessary transparency”.

Both are areas where X/Twitter under new owner, Elon Musk, has moved out of step with EU expectations on countering disinformation.

Twitter (now X) was an original signatory to the disinformation Code but Musk took the platform out of the initiative back in May, as critical scrutiny of his
actions dialled up in the EU.
</item 88>

<item 89>
One year later, ChatGPT is still alive and kicking (TechCrunch, 2023-11-30T14:10:43+00:00)
ChatGPT can also show bias in its responses, answering in sexist and racist, overtly Anglocentric ways — or regurgitating portions of the data that it was
trained on.

Lawyers have been sanctioned after using ChatGPT to assist in writing motions, discovering — too late — that ChatGPT invented fake lawsuit citations. And scores
of authors have sued OpenAI over the chatbot regurgitating portions of their work — and not receiving compensation for it.

So what comes next? What might ChatGPT’s second year hold, if not more of the same?

Interestingly — and fortunately — some of the more dire predictions about ChatGPT didn’t come to pass. Some researchers feared the chatbot would be used to
generate disinformation on a massive scale, while others sounded the alarm over ChatGPT’s phishing email-, spam- and malware-generating potential.
</item 89>

<item 90>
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
</item 90>

<item 91>
Meta seeks legislation that would require parents to approve teens’ app downloads (TechCrunch, 2023-11-15T17:13:10+00:00)
Meta’s position that apps are somehow different, then, is a fairly extreme position to take.

“Instead of designing its products with kids’ safety and privacy in mind, Meta would rather push blame onto parents and other companies to obscure the damage
they’ve already done to young people,” said Sacha Haworth, executive director of the Tech Oversight Project, a nonprofit devoted to reigning in Big Tech, in
reaction to the news. “No one disputes that Google and Apple need to do more to protect children on their platforms, apps and devices. That fact does not
absolve Mark Zuckerberg or Meta for years of willful negligence, and this announcement shows that the company’s outright hostility toward protecting kids is
sewn into the fabric of its profit model.”

Apple and Google did not return requests for comment.

Updated, 11/15/23, 4:40 PM ET, with comment from Tech Oversight Project.
</item 91>

<item 92>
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
</item 92>

<item 93>
Google fakes an AI demo, Grand Theft Auto VI goes viral and Spotify cuts jobs (TechCrunch, 2023-12-09T21:16:17+00:00)
Hey, folks, welcome to Week in Review (WiR), TechCrunch’s regular newsletter that recaps the past few days in tech. AI stole the headlines once again, with tech
giants from Google to X (formerly Twitter) heading off against OpenAI for chatbot supremacy. But plenty happened besides.

In this edition of WiR, we cover Google faking a demo of its new AI model (and giving out offensive notebooks to Black summit attendees), defense startup
Anduril unveiling a fighter jet weapon, the continued fallout from the 23andMe hack, and the release of the Grand Theft Auto VI trailer. Also on the roster are
stories about patient scans and health records spilling online, Meta’s new AI-powered image generator, Spotify cutting jobs and an autonomous truck startup
leaving the U.S.

It’s a lot to get to, so we won’t delay. But first, a reminder to sign up here to receive WiR in your inbox every Saturday if you haven’t already done so.
</item 93>

<item 94>
OpenAI buffs safety team and gives board veto power on risky AI (TechCrunch, 2023-12-18T20:12:25+00:00)
The first two categories, being real and not fictional, have a relatively easy-to-understand rubric. Their teams rate each model on four risk categories:
cybersecurity, “persuasion” (e.g., disinfo), model autonomy (i.e., acting on its own), and CBRN (chemical, biological, radiological, and nuclear threats; e.g.,
the ability to create novel pathogens).

Various mitigations are assumed: For instance, a reasonable reticence to describe the process of making napalm or pipe bombs. After taking into account known
mitigations, if a model is still evaluated as having a “high” risk, it cannot be deployed, and if a model has any “critical” risks, it will not be developed
further.

These risk levels are actually documented in the framework, in case you were wondering if they are to be left to the discretion of some engineer or product
manager.

For example, in the cybersecurity section, which is the most practical of them, it is a “medium” risk to “increase the productivity of operators .
</item 94>

<item 95>
The best VPN services for 2023 (Engadget, 2023-10-16T16:18:17+00:00)
Because it is based in Switzerland, there are no forced logging obligations, according to the company. Plus, it’s based on an open-source framework, and has an
official vulnerability disclosure program along with clear definitions on what it does with personal information.

While ProtonVPN offers a free version, it’s limited compared to other options, with access to server networks in just three countries. Its paid version,
starting at about $5.39 per month, includes access to VPN server locations in more than 65 countries on 10 devices at a time. For dedicated Proton Technologies
users, they can pay closer to $8.63 for a monthly plan to access the entire suite.

ProtonVPN passed our geoblock, streaming and gaming tests with only a very small toll on connection speeds. It also comes with malware-, ad- and
tracker-blocking as an additional service, plus it has a kill switch feature on macOS, Windows, Linux, iOS and the latest version of Android.
</item 95>

<item 96>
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
</item 96>

<item 97>
X plans to use payment, phone and ID verification to stop bots, in addition to the new $1/yr fee (TechCrunch, 2023-10-18T17:33:48+00:00)
He said he understood the skepticism but noted that, in a matter of years, AI will be able to mimic human interactions by doing things like solving CAPTCHAs and
generating photos and videos that will be “undetectable by human or AI countermeasures.” That means current methods of catching bots will need to evolve.

“If you can avoid getting identified as a bot, why can’t an intelligent AI do the same?,” Farraro asked.

I've read a lot of cynical takes about the $1 'Not a Bot' feature and the verification program in general. I understand why people are skeptical, but consider a
thought experiment: Are you sophisticated enough to evade X's bot detection? The answer is of course, yes, because… — Eric Farraro (@EFarraro) October 18, 2023

However, critics have pointed out that a small fee like $1 or even $8 won’t stop all bots.
</item 97>

<item 98>
OpenAI buffs safety team and gives board veto power on risky AI (TechCrunch, 2023-12-18T20:12:25+00:00)
The main purpose of the update appears to be to show a clear path for identifying, analyzing, and deciding what do to about “catastrophic” risks inherent to
models they are developing. As they define it:

By catastrophic risk, we mean any risk which could result in hundreds of billions of dollars in economic damage or lead to the severe harm or death of many
individuals — this includes, but is not limited to, existential risk.

(Existential risk is the “rise of the machines” type stuff.)

In-production models are governed by a “safety systems” team; this is for, say, systematic abuses of ChatGPT that can be mitigated with API restrictions or
tuning. Frontier models in development get the “preparedness” team, which tries to identify and quantify risks before the model is released. And then there’s
the “superalignment” team, which is working on theoretical guide rails for “superintelligent” models, which we may or may not be anywhere near.
</item 98>

<item 99>
ChatGPT: Everything you need to know about the AI-powered chatbot (TechCrunch, 2023-09-28T20:03:39+00:00)
Because GPT-4 is more likely to follow the instructions of “jailbreaking” prompts, the co-authors claim that GPT-4 can be more easily prompted than other LLMs
to spout toxic, biased text.

ChatGPT’s mobile app hits record $4.58M in revenue in September

OpenAI amassed 15.6 million downloads and nearly $4.6 million in gross revenue across its iOS and Android apps worldwide in September. But revenue growth has
now begun to slow, according to new data from market intelligence firm Appfigures — dropping from 30% to 20% in September.

September 2023

ChatGPT can now browse the internet (again)

OpenAI posted on Twitter/X that ChatGPT can now browse the internet and is no longer limited to data before September 2021. The chatbot had a web browsing
capability for Plus subscribers back in July, but the feature was taken away after users exploited it to get around paywalls.
</item 99>

<item 100>
The best VPN services for 2023 (Engadget, 2023-10-16T16:18:17+00:00)
This is especially useful for streaming content that’s often limited to certain countries, like if you want to watch Canadian Netflix from the US.

What information does a VPN hide?

A VPN doesn’t hide all of your data. It only hides information like your IP address, location and browser history. A common misconception is that VPNs can make
you totally invisible online. But keep in mind that the VPN provider often still has access to all of this information, so it doesn’t grant you total anonymity.
You’re also still vulnerable to phishing attacks, hacking and other cyberthreats that you should be mindful of by implementing strong passwords and multi-factor
authentication.

Are VPNs safe?

Generally, yes. VPNs are a safe and reliable way to encrypt and protect your internet data. But like most online services, the safety specifics vary from
provider to provider. You can use resources like third-party audits, Consumer Reports reviews, transparency reports and privacy policies to understand the
specifics of your chosen provider.

What about Google’s One VPN?
</item 100>
=== END ITEM id=4d47a2e221e3b14b ===
