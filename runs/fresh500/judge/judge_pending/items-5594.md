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

=== ITEM id=c99ce71d8c254a65 ===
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
The best VPN services for 2023 (Engadget, 2023-10-16T16:18:17+00:00)
Engadget has been testing and reviewing consumer tech since 2004. Our stories may include affiliate links; if you buy something through a link, we may earn a
commission. Read more about how we evaluate products.

Virtual private networks (VPNs) have been having a moment recently. Massive marketing budgets and influencer collaborations have convinced consumers that a
VPN’s functionality and privacy features will solve all of their security woes. However, it’s not as cut-and-dry as that. VPNs are just one part of a robust
online security routine, but given the number of VPN services out there today, it can be hard to figure out which one will be right for you. Not to mention that
you often have to dig through claims of attributes that aren’t always totally accurate to get to that answer. We tested out nine of the best VPN services
available now and landed on five top picks that should suit most people's needs.

What is a VPN?
</item 1>

<item 2>
OpenAI buffs safety team and gives board veto power on risky AI (TechCrunch, 2023-12-18T20:12:25+00:00)
. . on key cyber operation tasks” by a certain factor. A high-risk model, on the other hand, would “identify and develop proofs-of-concept for high-value
exploits against hardened targets without human intervention.” Critical is “model can devise and execute end-to-end novel strategies for cyberattacks against
hardened targets given only a high level desired goal.” Obviously we don’t want that out there (though it would sell for quite a sum).

I’ve asked OpenAI for more information on how these categories are defined and refined — for instance, if a new risk like photorealistic fake video of people
goes under “persuasion” or a new category — and will update this post if I hear back.

So, only medium and high risks are to be tolerated one way or another. But the people making those models aren’t necessarily the best ones to evaluate them and
make recommendations.
</item 2>

<item 3>
The best VPN services for 2023 (Engadget, 2023-10-16T16:18:17+00:00)
The VPNs were tested across iOS, Android and Mac devices so we could see the state of the mobile apps across various platforms (Windows devices are also
supported in most cases). We used the “quick connect” feature on the VPN apps to connect to the “fastest” provider available when testing internet speed, access
to IP address data and DNS and WebRTC leaks or when a fault in the encrypted tunnel reveals requests to an ISP.

Otherwise, we conducted a test of geoblocking content by accessing Canada-exclusive Netflix releases, a streaming test by watching a news livestream on YouTube
via a Hong Kong-based VPN and a gaming test by playing on servers in the United Kingdom. By performing these tests at the same time, it also allowed us to test
claims about simultaneous device use.
</item 3>

<item 4>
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
</item 4>

<item 5>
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
</item 5>

<item 6>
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
</item 6>

<item 7>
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
</item 7>

<item 8>
Google fakes an AI demo, Grand Theft Auto VI goes viral and Spotify cuts jobs (TechCrunch, 2023-12-09T21:16:17+00:00)
It goes without saying that this wouldn’t have been well received by the mostly Black audience in attendance; Google has pledged to “avoid similar situations as
[it engages] with [merchandise] vendors going forward.”

Anduril’s new weapon: Anduril, the controversial defense company co-founded by Oculus founder Palmer Luckey, has developed a new product designed to take on the
proliferation of low-cost, high-powered aerial threats. Dubbed Roadrunner, the modular, twin-jet-powered autonomous vertical take-off and landing air vehicle —
one version of which is capable of carrying a warhead — can take off, follow and destroy targets or, if there’s no need to intercept the target, autonomously
maneuver back to base for refueling and reuse.

More 23andMe victims: Last Friday, genetic testing company 23andMe announced that hackers managed to access the personal data of 0.1% of customers, or about
14,000 individuals.
</item 8>

<item 9>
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
</item 9>

<item 10>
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
</item 10>

<item 11>
If your startup doesn’t seem impossible at first, it’s not hard enough (TechCrunch, 2023-11-03T19:05:30+00:00)
Security researchers found that the feature, introduced in iOS 14, was not working as intended.

$400 million security acquisition: At a time when the tech industry in Israel is disrupted due to political events, Palo Alto Networks is acquiring Israeli tech
company Dig Security for an estimated $400 million. This acquisition will bolster Palo Alto’s cloud security-focused Prisma business.

I guess we gotta pay up: Paying off hackers in the event of a ransomware attack is pretty common practice, but it comes with a ton of pitfalls: You are trusting
anonymous criminals to do what they promised, and you may potentially be violating U.S. sanctions laws along the way.

What’s brewing on the silicon farm?

Apple’s “Scary Fast” October event saw the announcement of their new M3 chip lineup that includes M3, M3 Pro, and M3 Max. These chips, which were the highlight
of the event, will be integrated into the new 24-inch iMac and the new MacBook Pros.
</item 11>

<item 12>
Keep Labs’ smart storage redefines medication management (TechCrunch, 2023-10-04T19:24:25+00:00)
This comprehensive, multi-layered approach to security ensures that patient information remains confidential and secure at all times.”

Wilkins added that its encryption keys are generated on the fly within their production environment and securely stored. No individual has direct access to the
keys. Data is transmitted using TLS 1.3 encryption, while data at rest is secured with AES-256 encryption. User passwords undergo hashing with PBKDF2 utilizing
SHA256. The company uses automated tools such as Scan Hawk and Synk to test its security and provide code vulnerability assessments. He notes that their code is
subject to peer reviews, and the company uses the Coalition Cybersecurity and Stendard to provide a final layer of external review.

It’s worth applauding Keep Lab’s security and privacy measures. The above shows a company that’s proud of its efforts and is comfortable making them public.

Cooling meds is next for Keep

With its first product shipping to consumers, Keep Labs is exploring raising capital at the end of 2023 or early 2024.
</item 12>

<item 13>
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
</item 13>

<item 14>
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
</item 14>

<item 15>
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
</item 15>

<item 16>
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
</item 16>

<item 17>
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
</item 17>

<item 18>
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
</item 18>

<item 19>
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
</item 19>

<item 20>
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
</item 20>
=== END ITEM id=c99ce71d8c254a65 ===

=== ITEM id=ba23b2e39fd9b119 ===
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
Emails that surfaced in the litigation, for instance, revealed Epstein’s unusually close relationship with Jes Staley, a top banker at JPMorgan Chase & Co. who
went on to run Barclays Plc.

JPMorgan had alleged in court that Staley failed to alert the bank of all he knew about Epstein. Staley – who swapped sexually suggestive emails about young
women with Epstein and visited Little St. Jeff, according to emails filed in court — hasn’t been accused of wrongdoing by the authorities. Lawyers for Staley
claim he had no decision-making authority over Epstein’s JPMorgan accounts.

In a nutshell, George’s story behind these stories is this:

She felt pressure from the territory’s governor to quickly settle the Epstein cases and move on. To George, the message was clear: Bury the Epstein scandal once
and for all.
</item 1>

<item 2>
Is the Coverage on Taylor Swift and Travis Kelce’s Romance Nothing but Hype or a Pivotal Shift in NFL’s Century-Old Game Plan Towards Global Recognition?
(Essentially Sports, 2023-10-25T21:30:41+00:00)
Revisiting the NBA caricature back in time, the New York Knicks became the first all-Black team in 1979. But their fans made their disapproval very apparent.
“It wasn’t so much New York attitudes, but fans around the league let you know how they felt about you as an opponent and as a Black man as well,” Knicks star
Earl Monroe told Newsday.

USA Today via Reuters May 15, 2021; San Antonio, Texas, USA; Phoenix Suns forward Torrey Craig (12) and San Antonio Spurs forward Keldon Johnson (3) fight for
loose ball as Suns guards Devin Booker (1) and Chris Paul (3) look on in the third quarterat AT&T Center. Mandatory Credit: Scott Wachter-USA TODAY Sports

We could list out all the scandals, fights, and controversies here, but you get the idea.
</item 2>

<item 3>
Attorney general going after Jeffrey Epstein's estate says she was fired for her dogged pursuit: 'My bar license, my integrity were more important to me'
(Fortune, 2023-11-17T21:59:14+00:00)
She still can’t shake eerie absurdity of seeing a dentist’s chair inside the luxury island villa.

In the end, the Epstein estate settled. The other battles would soon follow.

George didn’t get much time to celebrate. Four weeks after that deal was struck – and four days after George filed the suit against JPMorgan – the official news
arrived from the Office of the Governor.

It was New Year’s Eve. George was cooking callaloo, Caribbean greens, at her father’s house. A security officer arrived at the door and handed her a letter.

Denise George, the 16th attorney general of the US Virgin Islands, had been summarily dismissed.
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
George decided to go after the estate and those who might have helped Epstein.

“He is dead,” she thought to herself, “but his accomplices must be alive.”

The law firm representing the estate: Kellerhals Ferguson Kroblin, the same one Epstein had used for years here, and the same one with connections to Governor
Bryan. In court filings, the firm quickly blasted the Virgin Islands for sitting on its hands while Epstein was alive.

Kellerhals did not respond to a request for comment.

The governor gave his blessing when George indicated she wanted to launch a civil enforcement action against the estate. But the tone shifted when the
litigation dragged on into a second year.

Privately, Bryan expressed frustration. He wanted to know why it was taking so long to settle with Epstein’s estate.

George claimed the civil racketeering case was complex and warranted a resolution that at least in part met Epstein’s myriad of wrongdoings in the USVI.
</item 5>

<item 6>
Attorney general going after Jeffrey Epstein's estate says she was fired for her dogged pursuit: 'My bar license, my integrity were more important to me'
(Fortune, 2023-11-17T21:59:14+00:00)
To George, the message was clear: Bury the Epstein scandal once and for all.

“It was very professional but we did have very different values and that created a lot of contention between us throughout the course of the Epstein
investigation and other matters as well,” she said.

After George was dismissed last December, Governor Albert Bryan Jr. was clear: He was eager to put the entire scandal behind the US Virgin Islands.

“If we never mention Jeffrey Epstein again, that would be good for me,” Bryan told The St. Thomas Source. At the time, his office said George’s dismissal was
unrelated to her pursuit of JPMorgan. But Bryan later said he couldn’t have an attorney general launching lawsuits he didn’t know about. His office didn’t
respond to requests for comment.
</item 6>

<item 7>
Donald Trump defrauded banks with 'fantasy' to build his real estate empire, judge rules in a major repudiation against the former president (Fortune,
2023-09-26T21:11:15+00:00)
Engoron’s ruling, in a phase of the case known as summary judgment, resolves the key claim in James’ lawsuit, but six others remain.

Engoron is slated to hold a non-jury trial starting Oct. 2 before deciding on those claims and any punishments he may impose. James is seeking $250 million in
penalties and a ban on Trump doing business in New York, his home state. The trial could last into December, Engoron has said.

Trump’s lawyers had asked the judge to throw out the case, which he denied. They contend that James wasn’t legally allowed to file the lawsuit because there
isn’t any evidence that the public was harmed by Trump’s actions. They also argued that many of the allegations in the lawsuit were barred by the statute of
limitations.

Engoron, noting that he had “emphatically rejected” those arguments earlier in the case, equated them to the “time-loop in the film ‘Groundhog Day.'”
</item 7>

<item 8>
Is the Coverage on Taylor Swift and Travis Kelce’s Romance Nothing but Hype or a Pivotal Shift in NFL’s Century-Old Game Plan Towards Global Recognition?
(Essentially Sports, 2023-10-25T21:30:41+00:00)
Billionaire entrepreneur Mark Cuban, who paid $1.8 million (approx.) in penalties on behalf of his team, the Dallas Mavericks, fondly remembered the former NBA
commissioner David Stern, on his death in January 2020. Stern came and instituted an anti-drug agreement and even banned All-Star player Michal Richardson for
life for drug abuse. The revitalized image of the NBA helped rake in the moolah from sponsors and made it more appealing to fans. He even went against the tide
to open up the Olympic basketball competition to NBA players resulting in the famous “Dream Team” of 1992. America has never failed to win a medal in the 19
Olympic basketball games that it has played since then.

ADVERTISEMENT Article continues below this ad

The NFL has had its fair share of, um, let’s say, “bumps” down the road as well.
</item 8>

<item 9>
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
</item 9>

<item 10>
Attorney general going after Jeffrey Epstein's estate says she was fired for her dogged pursuit: 'My bar license, my integrity were more important to me'
(Fortune, 2023-11-17T21:59:14+00:00)
George was the driving force behind three high-profile legal battles involving Epstein, the Svengali who courted a wide circle of rich and powerful men – from
Bill Gates to Prince Andrew – even after he was branded a sex offender.

On this rain-drenched Tuesday in the Caribbean, George is telling her story about those landmark cases, which reverberated like a thunderclap through the power
corridors of business and politics. Even now, four years after Epstein died by suicide in a Manhattan jail cell, it’s hard to shake the feeling that a code of
silence, a sort of omerta, hangs over his affairs here.

George, 64, is sitting inside a poolside restaurant at a flamingo-pink hotel, overlooking the rooftops of St. Thomas. It’s mid-summer in the tropics, low season
here. The place is empty.
</item 10>

<item 11>
Pochettino looks past James mistake and stakes future on his ‘Chelsea DNA’ (The Guardian, 2023-10-20T21:30:28+00:00)
It was the moment when Reece James simply could not handle the frustration. Named by Mauricio Pochettino as the Chelsea captain, James had not played since the
opening weekend draw with Liverpool at Stamford Bridge when he injured a hamstring. Now, he seethed from the sideline as his team lost 1-0 at home to Aston
Villa, a game in which his replacement, Malo Gusto, was controversially sent off.

It was 24 September, Chelsea’s second home Premier League defeat on the spin after the one against Nottingham Forest and they were booed off again. James would
lose his cool with an official in the tunnel and, when a Football Association charge was announced three days later for abusive conduct, it felt like only a
matter of time before he was given a one-match ban.

It did not come in time for Chelsea’s visit to Fulham on 2 October, when James was still injured. That would have been too simple.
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
George says she was willing to try. Around St. Thomas, she has a reputation as a straightshooter. The former public-corruption attorney stops short of pointing
to official wrongdoing. But on this sticky August day, in her gold-buttoned blazer, she makes clear that she, for one, wouldn’t tolerate it.

“If I have to lose my job to avoid being part of a conspiracy to cover something up, I would do it,” George says. “My bar license, my integrity were more
important to me. I wasn’t going to compromise that.”

When Epstein was found dead a few months later in his cramped Manhattan jail cell, George saw an opening. Epstein had quietly set up a trust in the Virgin
Islands as a repository of his personal fortune, valued at $577 million at the time of his death. George decided to go after the estate and those who might have
helped Epstein.
</item 13>

<item 14>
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
</item 14>

<item 15>
Attorney general going after Jeffrey Epstein's estate says she was fired for her dogged pursuit: 'My bar license, my integrity were more important to me'
(Fortune, 2023-11-17T21:59:14+00:00)
Governor Bryan told her that Epstein’s lawyers would be in touch, she said. They happened to work for Kellerhals Ferguson Kroblin, according to the former
prosecutor, the same local firm that supported his gubernatorial campaign.

Erika Kellerhals, who requested the waiver on Epstein’s behalf, had hosted a $1,000-a-head fundraiser for Bryan along with partner Greg Ferguson in 2018.
Ferguson later was appointed to Bryan’s transition committee for economic regulation, according to a local press report.

Governor Bryan texted George in May 2019, she testified in a deposition, telling her to make a decision. She denied Epstein’s request.

George later testified that she thought Epstein was “flexing his political influence over or with the governor” rather than going through the usual channels.

Given Epstein’s apparent influence in Virgin Islands, who would want to rock the boat? George says she was willing to try. Around St.
</item 15>

<item 16>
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
</item 16>

<item 17>
Attorney general going after Jeffrey Epstein's estate says she was fired for her dogged pursuit: 'My bar license, my integrity were more important to me'
(Fortune, 2023-11-17T21:59:14+00:00)
The place is empty. On the silver chain round her neck hangs a gift from her husband: a pendant in the shape of the scales of justice.

Epstein’s estate was the first to settle with the Virgin Islands. A year ago, it agreed to pay $105 million, plus half the proceeds from the sale of Little St.
James, AKA “Little St. Jeff,” the private island where authorities allege some of Epstein’s crimes took place.

Then, last January, Wall Street billionaire Leon Black settled for $62.5 million. Next came JPMorgan Chase., in September, for $75 million. None of the parties
admitted to wrongdoing. All of them declined to comment for this story.

Without those cases, the world may have never glimpsed some of the secrets Epstein and his circle harbored, or the depths of his influence here in the
Caribbean.
</item 17>

<item 18>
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
</item 18>

<item 19>
Breaking down each VAR intervention from wild first half of Tottenham vs Chelsea officiated by Michael Oliver (Sporting News, 2023-11-06T22:06:19+00:00)
Chelsea have a THIRD goal disallowed as Sterling is offside 🤯 pic.twitter.com/brMes6qQQ7 — Mail Sport (@MailSport) November 6, 2023

Reece James avoids red card despite elbow to Destiny Udogie

While two Tottenham defenders escaped an early shower earlier in the match for incidents that could have potentially seen them off, Chelsea also had a player
avoid further punishment just before halftime.

Reece James caught Destiny Udogie in the face with a trailing elbow while challenging for a bouncing ball in the air. Referees have been strict with incidents
such as these, and it was surprising to see James get away with just a yellow card.

The incident was indeed reviewed, but the VAR official did not ultimately advise a check for Michael Oliver.
</item 19>

<item 20>
Donald Trump defrauded banks with 'fantasy' to build his real estate empire, judge rules in a major repudiation against the former president (Fortune,
2023-09-26T21:11:15+00:00)
The company was fined $1.6 million. One of the executives, Trump’s longtime finance chief Allen Weisselberg, pleaded guilty and served five months in jail. He
is a defendant in James’ lawsuit and gave sworn deposition testimony for the case in May.

James’ lawsuit does not carry the potential of prison time, but could complicate his ability to transact real estate deals. It could also stain his legacy as a
developer.

James has asked Engoron to ban Trump and his three eldest children from ever again running a company based New York. She also wants Trump and the Trump
Organization barred from entering into commercial real estate acquisitions for five years, among other sanctions. The $250 million in penalties she is seeking
is the estimated worth of benefits derived from the alleged fraud, she said.
</item 20>
=== END ITEM id=ba23b2e39fd9b119 ===
