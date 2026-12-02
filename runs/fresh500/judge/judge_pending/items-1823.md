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

=== ITEM id=2d69d04f16b6d49c ===
Gold sentences and facts:
Sentence 0: James is seeking $250 million in penalties and a ban on Trump doing business in New York, his home state.
  Fact 0.0: James is seeking $250 million in penalties.
  Fact 0.1: James is seeking a ban on Trump doing business in New York.
  Fact 0.2: New York is Trump's home state.
Sentence 1: No apartment in New York City has ever sold for close to that amount, James said.
  Fact 1.0: No apartment in New York City has ever sold for close to that amount, according to James.
Sentence 2: The prosecution argues that was to mask a drop in the value of one of his other properties.
  Fact 2.0: The prosecution argues that a transaction was meant to mask a drop in the value of one of Trump's other properties.

Retrieved items:
<item 1>
Donald Trump defrauded banks with 'fantasy' to build his real estate empire, judge rules in a major repudiation against the former president (Fortune,
2023-09-26T21:11:15+00:00)
A judge ruled Tuesday that Donald Trump committed fraud for years while building the real estate empire that catapulted him to fame and the White House.

Judge Arthur Engoron, ruling in a civil lawsuit brought by New York’s attorney general, found that the former president and his company deceived banks, insurers
and others by massively overvaluing his assets and exaggerating his net worth on paperwork used in making deals and securing financing.

Engoron ordered that some of Trump’s business licenses be rescinded as punishment and said he would continue to have an independent monitor oversee the Trump
Organization’s operations.

A Trump spokesperson did not immediately respond to a request for comment on the ruling. Trump has long insisted he did nothing wrong.

The decision, days before the start of a non-jury trial in Attorney General Letitia James’ lawsuit, is the strongest repudiation yet of Trump’s carefully
coiffed image as a wealthy and shrewd real estate mogul turned political powerhouse.
</item 1>

<item 2>
Donald Trump defrauded banks with 'fantasy' to build his real estate empire, judge rules in a major repudiation against the former president (Fortune,
2023-09-26T21:11:15+00:00)
Beyond mere bragging about his riches, Trump, his company and key executives repeatedly lied about them on his annual financial statements, reaping rewards such
as favorable loan terms and lower insurance premiums, Engoron found.

Those tactics crossed a line and violated the law, the judge said, rejecting Trump’s contention that a disclaimer on the financial statements absolved him of
any wrongdoing.

“In defendants’ world: rent regulated apartments are worth the same as unregulated apartments; restricted land is worth the same as unrestricted land;
restrictions can evaporate into thin air; a disclaimer by one party casting responsibility on another party exonerates the other party’s lies,” Engoron wrote in
his 35-page ruling. “That is a fantasy world, not the real world.”

Manhattan prosecutors had looked into bringing a criminal case over the same conduct but declined to do so, leaving James to sue Trump and seek penalties that
could disrupt his and his family’s ability to do business in the state.
</item 2>

<item 3>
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
</item 3>

<item 4>
The FTX trial is bigger than Sam Bankman-Fried (The Verge, 2023-09-28T12:00:00+00:00)
That may be risky, but we already know that Bankman-Fried loves risk.

“Is he going to throw the entire industry under the bus?” Wong asks. “An idea like, ‘Everyone was doing this, it’s not fair I’m the only one who was charged?’”
That may not fly in a court of law, but it could absolutely damage public perception of crypto at large.

For instance, just before he was arrested, Bankman-Fried brought forward messages from a crypto group chat in testimony he planned to give before Congress. In
that testimony, he primarily blames Binance and his lawyers at the firm Sullivan & Cromwell.

It’s possible other messages from group chats may be brought into evidence during the trial. That can potentially be embarrassing for the whole industry, Wong
says.

“You can imagine some of these founders, CEOs, people of that echelon talk to each other somewhat informally about what’s going on,” she says.
</item 4>

<item 5>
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
</item 5>

<item 6>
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
</item 6>

<item 7>
SBF, riding high on FTX, reportedly offered $5B to Trump to cancel President re-run (TechCrunch, 2023-10-02T13:11:07+00:00)
You can tell he had no experience in management or handling such big undertakings. I think he was in way over his head,” Ayelet Noff, the CEO and founder of
public relations firm Sliced Brand, which represents a number of cryptocurrency businesses, told TechCrunch. “I think he does a disservice to the whole
community. He pushed back crypto adoption by at least a year or two. Each time one of these things happens it brings back the whole market. It’s two steps
forward and one step back.”

The Michael Lewis interview is infuriating. SBF was a scumbag, and now we need to hear about his “tragic fall” in the MSM because Sam told them he was an
“effective altruist” and people like Michael Lewis were so far up his ass they couldn’t tell truth from fiction.
</item 7>

<item 8>
Binance to pay $4.3B in fines and CEO ‘CZ’ to step down, plead guilty to anti-money laundering charges (TechCrunch, 2023-11-21T17:34:32+00:00)
Attorney General Merrick Garland said in a statement.

Binance, Zhao and other related parties “knowingly failed to register as a money services business” and violated the Bank Secrecy Act by failing to implement an
anti-money laundering program, a filing on the charges stated. It added that the respective parties allegedly violated U.S. economic sanctions “in a deliberate
and calculated effort to profit from the U.S. market,” without following U.S. laws.

The crypto exchange collected about $1.35 billion in trading fees from U.S. customers, according to Chairman Rostin Behnam of the CFTC. According to court
documents, Zhao told Binance employees it was “better to ask for forgiveness than permission” and prioritized the exchange’s growth there over complying with
U.S. law.

“Any institution, wherever located, that wants to reap the benefits of the U.S.
</item 8>

<item 9>
The $777 million surprise: Donald Trump is getting richer (The Age, 2023-11-07T22:22:05+00:00)
Thousands of pages of exhibits detailing the performance of his assets made available during the trial have provided a deeper look into his fortune. The former
president’s 2021 statement of financial condition, filed as part of the lawsuit, pegged his net worth at $US4.5 billion. Bloomberg’s calculation has
consistently been below Trump’s figures. At the same time, Bloomberg measured the value of some Trump properties higher than what New York state claims. Trump
took the stand and testified that the properties whose values he’s accused of inflating were actually undervalued, based on the premium his “brand” adds. He
also said that banks didn’t rely on his statements of financial condition when weighing loans. “They just weren’t a very important element in banks’
decision-making process,” Trump told the court. “And we’ll explain that as this trial goes along.” Here’s a look at New York state’s valuation of four
high-profile Trump properties where the prosecution alleges fraud occurred, along with Bloomberg’s own approach to assessing the assets.
</item 9>

<item 10>
In the end, the FTX trial was about the friends screwed along the way (The Verge, 2023-10-26T12:00:00+00:00)
It is easy to lie with words and harder to lie with money. Bankman-Fried went around telling people that he wanted to make a lot of money to give it away, an
idea of the Effective Altruism movement that Bankman-Fried affiliated himself with — but the amount of money he funneled to his Paper Bird vehicle alone was ten
times the size of his philanthropic spending as outlined by Easton. And it was all vastly outweighed by his investments — the places where he could prove he was
very smart by investing in the right companies early.

And in brief, explosive testimony, former FTX lawyer Can Sun demonstrated what Bankman-Fried’s tactic was. During the days in November when the exchange
imploded, Bankman-Fried was trying to raise money from Apollo, the private equity group. Apollo wanted an explanation for what had happened, and so
Bankman-Fried came to Sun to ask him to come up with justifications for the missing funds.
</item 10>

<item 11>
The FTX trial is bigger than Sam Bankman-Fried (The Verge, 2023-09-28T12:00:00+00:00)
Bankman-Fried is accused of using “billions of dollars in misappropriated FTX customer deposits” to help buy more than $200 million of real estate for himself,
make billions of dollars of investments for his own interest, and repay Alameda’s lenders, according to the indictment, Additionally, Bankman-Fried allegedly
used more than $100 million of customer funds to make political contributions; prosecutors can show evidence of those contributions in this trial, even though
they aren’t part of the charges brought. A second trial is scheduled for March 2024, with additional charges.

Before his fall, Bankman-Fried made himself out to be the Good Boy of crypto — the trustworthy face of a sometimes-shady industry. He was also very interested
in publicity, sitting for many interviews both before and after the fall of FTX. The quick rise of FTX as an industry force was at least in part due to
Bankman-Fried’s appetite for attention.
</item 11>

<item 12>
The $777 million surprise: Donald Trump is getting richer (The Age, 2023-11-07T22:22:05+00:00)
Trump’s Fifth Avenue penthouse Trump’s valuation (2021): $US131.3 million, Bloomberg valuation (2023): $US40 million, New York valuation: No current estimate
available Trump’s penthouse apartment at Trump Tower has been an integral part of his image for 40 years, so it’s not surprising that one of the world’s masters
of hyperbole exaggerated its size for most of that time. Trump’s penthouse apartment at Trump Tower has been an integral part of his image for 40 years. Credit:
AP Between 2011 and 2016, Trump valued his apartment based on it being 30,000 square feet (2,787 square metres) in size — almost triple its actual measurement
of 10,996 square feet. Because of this, New York State arrived at a valuation that was about a third of Trump’s in those years. They haven’t provided a more
recent estimate.

Space inflation wasn’t the only issue.
</item 12>

<item 13>
Is Sam Bankman-Fried’s defense even trying to win? (The Verge, 2023-10-04T23:02:14+00:00)
“Sam acted in good faith and took reasonable business measures” is a pretty hard pill to swallow with that in mind.

Man, it’s no good when your defense lawyer has just made you sound worse than the prosecution already did. And while Cohen tried to make the common white-collar
defense argument that Bankman-Fried, as CEO, was simply too busy to oversee what everyone did every day, he just made me more suspicious. That’s why you hire a
risk officer and delegate! That’s the whole point! I could barely even hear Cohen blaming Caroline Ellison and Changpeng “CZ” Zhao for the debacle over the “no
risk officer” ringing in my ears.

Following the defense’s opening statements, things got still worse for Bankman-Fried. The prosecution called its first witness, Marc-Antoine Julliard, whose
money got stuck on FTX. Juilliard, who was born in Paris and lives in London, testified that he trusted FTX because Bankman-Fried came across as a leading
figure of the industry.
</item 13>

<item 14>
The FTX trial is bigger than Sam Bankman-Fried (The Verge, 2023-09-28T12:00:00+00:00)
We have some inkling of what the government will be arguing thanks to the filings prosecutors are making in this case. They argue that Bankman-Fried lied about
consumer protection and that Bankman-Fried’s statements that FTX was “avoiding or managing conflicts of interest” and that “as a general principle FTX
segregates customer assets from its own assets across our platforms” were lies, in a superseding indictment filed August 14th.

The indictment also says that there were special features in FTX’s code that “permitted Alameda to spend and withdraw unlimited amounts of money from FTX,”
which were created at Bankman-Fried’s direction. That effectively exempted Alameda from the kinds of risk management other customers faced. At the same time,
the government alleges, “Bankman-Fried publicly and repeatedly asserted that Alameda did not have privileged access to FTX.”
</item 14>

<item 15>
SBF, riding high on FTX, reportedly offered $5B to Trump to cancel President re-run (TechCrunch, 2023-10-02T13:11:07+00:00)
We find out that the gravitational pull of cargo shorts was a tough one to pull away from: The suit SBF brought to wear to the McConnell meeting was tightly
balled up under his arm with his dress shoes falling out of the middle of the bundle. We’ve all been there, Sam. (Well, perhaps not Anna.)

Lewis also claimed that SBF had concocted a plan to buy off Trump, to get him not to run again for president.

“Like how much would it take to get an answer?” Lewis recounted. “There was a number that was kicking around… this was $5 billion.” He said that Sam was never
sure whether that figure came directly from Trump. And no, we don’t find out if he ever did wire anything to camp Trump. That would be a wonderful detail to get
teased out in the trial, though.
</item 15>

<item 16>
Donald Trump defrauded banks with 'fantasy' to build his real estate empire, judge rules in a major repudiation against the former president (Fortune,
2023-09-26T21:11:15+00:00)
Engoron rejected that argument when the defense previously sought to have the case thrown out.

The judge said the disclaimer on the financial statements “makes abundantly clear that Mr. Trump was fully responsible for the information contained within”
them and that “allowing blanket disclaimers to insulate liars from liability would completely undercut” the “important function” that such statements serve “in
the real world.”

James’ lawsuit is one of several legal headaches for Trump as he campaigns for a return to the White House in 2024. He has been indicted four times in the last
six months — accused in Georgia and Washington, D.C., of plotting to overturn his 2020 election loss, in Florida of hoarding classified documents, and in
Manhattan of falsifying business records related to hush money paid on his behalf.

The Trump Organization was convicted of tax fraud last year in an unrelated criminal case for helping executives dodge taxes on extravagant perks such as
Manhattan apartments and luxury cars.
</item 16>

<item 17>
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
</item 17>

<item 18>
How is it still getting worse for Sam Bankman-Fried? (The Verge, 2023-10-12T23:08:14+00:00)
The recording was later sent to Drappi, who sent it to the government. Joseph Bankman, the defendant’s father and a senior advisor to FTX’s philanthropic arm,
wasn’t in the room for the recording. Barbara Fried looked unhappy, rubbing her left temple as though she had a tremendous headache.

And in a small miracle of pacing, the government got Zac Prince, the founder and former CEO of crypto lender BlockFi, on the stand just long enough to blame
FTX’s bankruptcy for BlockFi’s subsequent bankruptcy before we broke for the day.

I’ve been asked by some people why the reporting coming out of the trial seems so skewed toward the prosecution. There’s an answer for this: the prosecution has
put together a strong, comprehensive indictment of Bankman-Fried’s behavior at FTX and Alameda. The defense, so far, has managed to do almost nothing in
response.
</item 18>

<item 19>
Sam Bankman-Fried was a terrible boyfriend (The Verge, 2023-10-10T23:50:21+00:00)
But by the end of the day, that all seemed like a sideshow. Bankman-Fried had been vibrating slightly during Wang’s testimony. During Ellison’s testimony, his
bouncing became more noticeable.

Ellison was hunched in on herself as she walked into the courtroom, wearing a dusty rose dress with a gray blazer over it, looking less like an executive than
like a girl who’s borrowed her boyfriend’s coat because she’s cold. When the prosecution asked her to identify Bankman-Fried, she had trouble finding him and
gazed around the courtroom for more than 20 seconds — apparently he was incognito with his new haircut. After she did spot him, she was asked to identify him,
which she did by identifying him as wearing a suit. This got chuckles from the rest of the defense table, also all in suits.

She listed off the crimes she’d already pleaded guilty to and added that Bankman-Fried “directed me to commit these crimes,” Ellison said.
</item 19>

<item 20>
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
</item 20>

<item 21>
Donald Trump defrauded banks with 'fantasy' to build his real estate empire, judge rules in a major repudiation against the former president (Fortune,
2023-09-26T21:11:15+00:00)
James, a Democrat, sued Trump and the Trump Organization a year ago, alleging a pattern of duplicity that she dubbed “the art of the steal,” a twist on the
title of Trump’s 1987 business memoir “The Art of the Deal.”

The lawsuit accused Trump and his company of routinely inflating the value of assets like skyscrapers, golf courses and his Mar-a-Lago estate in Florida,
padding his bottom line by billions.

Among the allegations were that Trump claimed his Trump Tower apartment in Manhattan — a three-story penthouse replete with gold-plated fixtures — was nearly
three times its actual size and valued the property at $327 million. No apartment in New York City has ever sold for close to that amount, James said.

Trump valued Mar-a-Lago as high as $739 million — more than 10 times a more reasonable estimate of its worth.
</item 21>

<item 22>
SBF’s trial starts soon, but how did he — and FTX — get here? (TechCrunch, 2023-10-01T14:00:29+00:00)
U.S. Attorney Damian Williams called Bankman-Fried’s alleged crimes “one of the biggest financial frauds in American history,” in a press conference.

The aftermath

FTX co-founder and former CTO Gary Wang, and Alameda Research’s former CEO, Caroline Ellison, both pleaded guilty in December 2022 to federal criminal charges
in relation to the FTX collapse. They’re also facing civil penalties from the U.S. Securities and Exchange Commission (SEC) and Commodity Futures Trading
Commission (CFTC) alongside the criminal charges. Wang and Ellison plan to cooperate with prosecutors and will be major witnesses in the trial, given their
close ties to Bankman-Fried, FTX and Alameda.

In January, Bankman-Fried pleaded not guilty to all counts, which include wire fraud, conspiracy to commit money laundering and conspiracy to misuse customer
funds. He could face up to 115 years in jail if convicted on all charges.
</item 22>

<item 23>
Binance to pay $4.3B in fines and CEO ‘CZ’ to step down, plead guilty to anti-money laundering charges (TechCrunch, 2023-11-21T17:34:32+00:00)
The DOJ charges against Binance come over five months after the U.S. Securities and Exchange Commission accused the exchange and Zhao of lying to regulators
about its operations, filing 13 charges against the defendants in the federal case. Zhao and Binance were allegedly “intimately involved” in directing the
trading entity’s business operations and providing crypto-related services to the Binance.US platform, which claims it’s an independent exchange in the SEC
filing.

In late March the U.S. CFTC also filed a suit against Binance, Zhao and its Chief Compliance Officer Samuel Lim for allegedly breaking trading and derivatives
rules.

Binance has made headlines this past year for a range of reasons, including Zhao’s comments contributing to the collapse of FTX, which was once one of its top
competitors. In April, Binance.US, its American sister company, broke off its $1.3 billion deal to buy crypto broker Voyager Digital’s assets due to a “hostile
and uncertain regulatory climate.”
</item 23>

<item 24>
SBF’s trial starts soon, but how did he — and FTX — get here? (TechCrunch, 2023-10-01T14:00:29+00:00)
In a published DM exchange with a Vox reporter, he said he regretted filing for bankruptcy and thought that “regulators make everything worse.”

SBF arrested

Bankman-Fried was arrested in December 2022 in the Bahamas, where FTX was based. He was then extradited to the U.S. to face a number of criminal charges. He was
released on a $250 million bail bond, and he remained under house arrest at his parents’ home in Palo Alto. This was revoked in August after he was accused of
intimidating Alameda’s former CEO, Caroline Ellison, by leaking her private diary.

Ray represented the company during a House Financial Services Committee hearing regarding FTX. When asked whether the firm had significant risk management
systems, Ray said at the time that “there were virtually no internal controls and no separateness whatsoever” and added that he did not “trust a single piece of
paper” in the exchange’s organization. U.S.
</item 24>

<item 25>
The $777 million surprise: Donald Trump is getting richer (The Age, 2023-11-07T22:22:05+00:00)
They haven’t provided a more recent estimate.

Space inflation wasn’t the only issue. Between 2014 and 2015, Trump increased the value of the apartment to $US327 million from $US200 million. The prosecution
argues that was to mask a drop in the value of one of his other properties. “A discrepancy of this order of magnitude, by a real estate developer sizing up his
own living space of decades, can only be considered fraud,” Judge Arthur Engoron wrote in a September ruling. ‘The company has never been stronger and never
been better.’ Eric Trump Bloomberg values the property using recent Trump Tower sales, as well as those of comparable Manhattan penthouses. While some splashy
residences in much newer buildings on so-called Billionaires Row have listed for well in excess of $US100 million, they typically boast higher ceilings, more
up-to-date finishes, contemporary layouts, outdoor space and better views.
</item 25>

<item 26>
Sam Bankman-Fried didn’t ask where the $8 billion went (The Verge, 2023-10-31T19:52:07+00:00)
Let’s say I am the owner of a hedge fund, and one fine June day, my employees come to me and say, “Hey, Liz, we have an accounting problem. We are missing
several billion dollars.” How would I react?

I have been wondering this since Danielle Sassoon walked Sam Bankman-Fried through his reaction to the FTX software bug fixed by Adam Yedidia. In my case, there
would probably be shouting? Like, a lot of shouting. I would also probably have my assistant figure out which law enforcement agency to call immediately.
Misplacing $900 million is a five-alarm fire even for Citibank; misplacing several billion is kicking over a lantern in Chicago in 1871.

Obviously, this is not how Bankman-Fried reacted to the software bug that overestimated the amount Alameda owed to FTX by about $8 billion. Nor is it how he
reacted to finding out that even after fixing the bug, Alameda still owed FTX about $8 billion.
</item 26>

<item 27>
Sex, Signal messages, and sabotaging FTX's code: SBF execs and Bahamas roommates tell all in court (Cnbc | World Business News Leader,
2023-10-06T20:17:00+00:00)
Bankman-Fried faces seven federal charges, including wire fraud, securities fraud and money laundering, that could put him in prison for the rest of his life.
Thus far, Bankman-Fried, 31, has remained mostly quiet in court intently listening to witnesses and at times writing notes to his attorneys. But as Wang
testified against him, Bankman-Fried looked visibly upset, shifting his gaze from his former friend to the ground, and at one point putting his head in his
hands.

Sam Bankman-Fried listens as Assistant U.S. Attorney Nicolas Roos questions Gary Wang during Bankman-Fried's fraud trial over the collapse of FTX, the bankrupt
cryptocurrency exchange, at Federal Court in New York City, U.S., October 6, 2023, in this courtroom sketch. Jane Rosenberg | Reuters

Wang, 30, was technology chief for FTX, which spiraled into bankruptcy in November.
</item 27>

<item 28>
In the end, the FTX trial was about the friends screwed along the way (The Verge, 2023-10-26T12:00:00+00:00)
A substantial chunk had been spent on various investments, including in the celebrity-connected venture firm K5, trading firm Modulo (co-founded by one of
Bankman-Fried’s ex-girlfriends), and AI company Anthropic.

Another $413 million had gone directly to Bankman-Fried himself, through his wholly-owned company Paper Bird. “Outflows to insiders,” which suggested Singh’s
not-quite-loans were included, was $192 million; real estate was another $228 million; and the donations to Gabe Bankman-Fried’s Guarding Against Pandemics,
combined with the philanthropy from the FTX Foundation, totaled less than $40 million.

It is easy to lie with words and harder to lie with money.
</item 28>

<item 29>
Sex, Signal messages, and sabotaging FTX's code: SBF execs and Bahamas roommates tell all in court (Cnbc | World Business News Leader,
2023-10-06T20:17:00+00:00)
Witness Adam Yedidia answers questions during Sam Bankman-Fried fraud trial over the collapse of FTX, the bankrupt cryptocurrency exchange, at Federal Court in
New York City, October 5, 2023, in this courtroom sketch. Jane Rosenberg | Reuters

Two of Sam Bankman-Fried's former friends from MIT, who also worked at crypto exchange FTX while living with the company's founder in the Bahamas, took the
stand in a Manhattan courtroom this week to testify against their former classmate, confidant, and boss — a man who allegedly ran a crypto empire that defrauded
thousands of customers out of billions of dollars. Gary Wang, the lesser-known co-founder of FTX, was asked by Assistant U.S. Attorney Nicolas Roos on Thursday,
"Did you commit financial crimes while working at FTX?" "Yes," responded Wang.
</item 29>

<item 30>
In the end, the FTX trial was about the friends screwed along the way (The Verge, 2023-10-26T12:00:00+00:00)
Singh also said Gabe had an assistant fly to the Bahamas with a stack of blank checks for Singh to sign.

Wang, Singh, and Ellison are now felons. Even if they never do time — and they may very well be imprisoned or subjected to house arrest — their lives are
irrevocably changed, not least by whatever restitution requirements they are subjected to. They are barred from taking certain kinds of jobs. And of course,
there is the publicity. Bankman, Fried, and Gabe Bankman-Fried’s reputations are tarnished; in the political arenas where they once operated, they are suddenly
undesirable.

It is a Greek tragedy, precipitated by one man’s character flaw: the arrogance of Sam Bankman-Fried.
</item 30>

<item 31>
Sen. Robert Menendez, facing bribery charges, stumps bank CEOs by asking how much their firms paid in settlements for allegedly ripping off consumers (Fortune,
2023-12-06T21:36:17+00:00)
Executives and legislators discussed new regulations that would require the big banks to keep larger capital reserves. The big banks argued the new rules would
limit their ability to lend to lower and middle income buyers. In contrast, committee chair Senator Sherrod Brown (D-Ohio) disagreed and said any reduced
lending would be due to banks prioritizing riskier investments that have higher returns.

“You’d rather fund risky trading and derivatives bets than boring bread and butter small business lending,” Brown said in his opening remarks.

The indicted Menendez also framed some of the banks’ unpopular practices, like overdraft fees, as a decision rather than a necessity.

“Charging the fees is a choice—one that disproportionately harms Black and brown communities, Menendez said. Getting rid of overdraft fees would “change the
course of events for a significant part of [your] consumer base.”

Research points to the fact that overdraft fees disproportionately affect Black and Hispanic customers.
</item 31>

<item 32>
Sen. Robert Menendez, facing bribery charges, stumps bank CEOs by asking how much their firms paid in settlements for allegedly ripping off consumers (Fortune,
2023-12-06T21:36:17+00:00)
Sen. Bob Menendez (D-N.J.), charged with bribery, gave Wall Street bank executives a pop quiz about their own corporate misbehavior that they all failed.

On Wednesday, at a congressional hearing, the embattled Menendez grilled Wall Street executives about how much money the Consumer Financial Protection Bureau
ordered each of their firms to pay back to consumers for allegedly violating federal laws including charging illegal junk fees and opening fake customer
accounts. Through his questioning, the senator was attempting to show that, contrary to what the bank CEOs argued, new financial regulations do benefit everyday
customers.

Menendez directed his arrows at four retail bank CEOs—all of whom were unable to respond. He started with JPMorgan Chase CEO Jamie Dimon and moved down a long
table asking Bank of America’s Brian Moynihan, Citigroup CEO Jane Fraser, and Wells Fargo CEO Charles Scharff how much each had “returned to customers in the
form of redresses and payments at the direction of CFPB?”
</item 32>

<item 33>
Attorney general going after Jeffrey Epstein's estate says she was fired for her dogged pursuit: 'My bar license, my integrity were more important to me'
(Fortune, 2023-11-17T21:59:14+00:00)
She still can’t shake eerie absurdity of seeing a dentist’s chair inside the luxury island villa.

In the end, the Epstein estate settled. The other battles would soon follow.

George didn’t get much time to celebrate. Four weeks after that deal was struck – and four days after George filed the suit against JPMorgan – the official news
arrived from the Office of the Governor.

It was New Year’s Eve. George was cooking callaloo, Caribbean greens, at her father’s house. A security officer arrived at the door and handed her a letter.

Denise George, the 16th attorney general of the US Virgin Islands, had been summarily dismissed.
</item 33>

<item 34>
Donald Trump defrauded banks with 'fantasy' to build his real estate empire, judge rules in a major repudiation against the former president (Fortune,
2023-09-26T21:11:15+00:00)
Trump’s figure for the private club and residence was based on the idea that the property could be developed for residential use, but deed terms prohibit that,
James said.

Trump has denied wrongdoing, arguing in sworn testimony for the case that it didn’t matter what he put on his financial statements because they have a
disclaimer that says they shouldn’t be trusted. He told James at the April deposition, “You don’t have a case and you should drop this case.”

“Do you know the banks were fully paid? Do you know the banks made a lot of money?” Trump testified. “Do you know I don’t believe I ever got even a default
notice, and even during COVID, the banks were all paid? And yet you’re suing on behalf of banks, I guess. It’s crazy. The whole case is crazy.”

Engoron rejected that argument when the defense previously sought to have the case thrown out.
</item 34>

<item 35>
Sam Bankman-Fried was a terrible boyfriend (The Verge, 2023-10-10T23:50:21+00:00)
In those cases, it was possible to have a negative balance in a specific coin. It was not, however, possible for those accounts to avoid liquidation, as Wang
testified Alameda could do — or to have an overall negative balance. But I’m betting the defense is hoping the jurors will throw up their hands in confusion
thinking about this.

“We ultimately took about $14 billion, some of which we were not able to pay back.”

Wang didn’t exactly help himself out, either. Apparently, what Wang said in court contradicted something he’d said in earlier interviews with the government
about market making. I say “apparently” because Everdell was probably giving him his previous testimony to refresh his recollection, but Wang was insisting he
didn’t remember. In any event, whatever Wang was shown wasn’t submitted as evidence or shown to the court. I got the gist, though, and I bet the jury did, too —
probably the strongest work the defense has done so far.
</item 35>

<item 36>
Is Sam Bankman-Fried a bad ‘man’ or a good ‘boy’? Lawyers swap opening statements before first witnesses take the stand (Fortune, 2023-10-04T23:32:53+00:00)
Rather, he was willing to give up his personal wealth to make customers whole, Cohen argued.

“In the end, Sam started and built two billion-dollar businesses,” he concluded. “He didn’t steal any money.”

A Frenchman who lives in London testifies in New York

After lawyers from both sides depicted two very different Bankman-Frieds, the prosecution called its first two witnesses to the stand—and they weren’t
blockbuster names or former lieutenants-turned-government-cooperators, like Ellison.

The first was a victim: Marc-Antoine Julliard, a Paris-born cocoa trader who lives in London. In 2021, Julliard, who had coiffed hair and spoke with a strong
French accent, decided to invest in crypto and landed on FTX as his exchange of choice, where he traded cryptocurrencies like Bitcoin and Dogecoin.

On Nov. 8, in the crypto exchange’s final few days, he tried to pull out his cash and crypto.
</item 36>

<item 37>
Sex, Signal messages, and sabotaging FTX's code: SBF execs and Bahamas roommates tell all in court (Cnbc | World Business News Leader,
2023-10-06T20:17:00+00:00)
Assistant United States Attorney Nicolas Roos questions Gary Wang during Sam Bankman-Fried's fraud trial over the collapse of FTX, the bankrupt cryptocurrency
exchange, at Federal Court in New York City, U.S., October 6, 2023, in this courtroom sketch. Jane Rosenberg | Reuters

An $8 billion bug

Adam Yedidia, who was the prosecution's second witness on Wednesday, continued his testimony on Thursday. Yedidia met Bankman-Fried in college at MIT, and the
pair remained close friends. Yedidia, assuming a robotic posture on the stand, worked out of FTX's Hong Kong office from January to October of 2021 and then in
the Bahamas until last year's collapse. In his testimony, he referred to a group Signal thread called "People of the House," referring to Bankman-Fried's $35
million penthouse, where many employees lived.
</item 37>

<item 38>
Sex, Signal messages, and sabotaging FTX's code: SBF execs and Bahamas roommates tell all in court (Cnbc | World Business News Leader,
2023-10-06T20:17:00+00:00)
"FTX was not fine and assets were not fine," Wang testified. On Nov. 12, after FTX declared bankruptcy, Bankman-Fried asked Wang to drive with him to the
Bahamas Securities Commission for a meeting. On the drive, Bankman-Fried told Wang to transfer assets to Bahamian liquidators because he believed they would
allow him to maintain control of the company. Wang said he wasn't in the meeting with the securities authority, though Bankman-Fried's dad was present.



Wang said he returned to the U.S. and met with prosecutors the next day. He faces up to 50 years in prison when he faces a judge for sentencing following this
trial. He told jurors he signed a six-page cooperation agreement that requires him to meet with prosecutors, answer their questions truthfully and turn over
evidence.
</item 38>

<item 39>
How is it still getting worse for Sam Bankman-Fried? (The Verge, 2023-10-12T23:08:14+00:00)
I was ready to hear this pursued further — but then it, too, was dropped.

I think the defense was also trying to suggest that the government had coerced Ellison’s testimony, by suggesting that she had pleaded guilty to a charge of
defrauding investors that she couldn’t have been involved in. After all, she didn’t prepare materials for them. Unfortunately, she did say that she had
conversations with investors as part of their due diligence — and, of course, Alameda was taking on losses from FTX to keep FTX’s balance sheet pristine. This
line of questioning felt like a waste of time.

There were rather a lot of sidebars during the cross-examination, to the point that when one occurred, several jurors looked entertained. There were a few
yesterday, too, including one in which the prosecution complained that Bankman-Fried was visibly scoffing at Ellison’s answers, according to the court
transcript.
</item 39>

<item 40>
The $777 million surprise: Donald Trump is getting richer (The Age, 2023-11-07T22:22:05+00:00)
Mar-a-Lago Trump’s valuation (2021): $US612.1 million , Bloomberg valuation (2023): $US240 million, New York’s valuation (2021): $US27.6 million It’s fair to
say that Trump’s most famous property these days is no longer New York’s Trump Tower but his Mar-a-Lago Club, the historic Palm Beach estate built by Marjorie
Merriweather Post in the 1920s that he now calls home. New York’s valuation of Donald Trump’s Mar-a-Lago estate has raised eyebrows. Credit: AP The sprawling
resort has been at the centre of some publicised post-presidency scandals, from classified documents being kept in one of its bathrooms to the location where
Trump is said to have shared nuclear submarine secrets with Australian businessman Anthony Pratt — something that Trump denies.

It’s also a major focus in Trump’s fraud lawsuit. Trump made a series of agreements with Palm Beach County and the National Trust for Historic Preservation for
Mar-a-Lago to be used only as a club, giving up any development rights.
</item 40>

<item 41>
Attorney general going after Jeffrey Epstein's estate says she was fired for her dogged pursuit: 'My bar license, my integrity were more important to me'
(Fortune, 2023-11-17T21:59:14+00:00)
The place is empty. On the silver chain round her neck hangs a gift from her husband: a pendant in the shape of the scales of justice.

Epstein’s estate was the first to settle with the Virgin Islands. A year ago, it agreed to pay $105 million, plus half the proceeds from the sale of Little St.
James, AKA “Little St. Jeff,” the private island where authorities allege some of Epstein’s crimes took place.

Then, last January, Wall Street billionaire Leon Black settled for $62.5 million. Next came JPMorgan Chase., in September, for $75 million. None of the parties
admitted to wrongdoing. All of them declined to comment for this story.

Without those cases, the world may have never glimpsed some of the secrets Epstein and his circle harbored, or the depths of his influence here in the
Caribbean.
</item 41>

<item 42>
Sam Bankman-Fried didn’t ask where the $8 billion went (The Verge, 2023-10-31T19:52:07+00:00)
He did. But — I did hear these words uttered aloud in a court of law this morning, I am not creative enough to make this kind of thing up — his employees told
him “they were busy and I should stop asking questions because it was distracting.”

Yedidia — Bankman-Fried’s college friend, Bahamas roommate, and employee at FTX — had testified that he’d asked Bankman-Fried about the $8 billion hole on a
padel tennis court in their luxury complex in June or July. Today, in testimony, Bankman-Fried seemed to be trying to deny that conversation had ever taken
place. It was not until Judge Lewis Kaplan intervened to ask if Bankman-Fried had ever been told by Yedidia about that money, in words or in substance, that
Bankman-Fried admitted he’d been told.
</item 42>

<item 43>
Sam Bankman-Fried was a terrible boyfriend (The Verge, 2023-10-10T23:50:21+00:00)
(Fraud, conspiracy to commit fraud, and money laundering, in case you were wondering.) “We ultimately took about $14 billion, some of which we were not able to
pay back.” She tilted her head down to answer the questions, then lifted her head when she’d finished her answer.

Bankman-Fried called this being “risk-neutral,” which seems like a fancy way of saying he was a gambling addict

In Ellison’s telling, Alameda was troubled from her earliest time there in 2018. “Shortly after I started, I learned the company was in worse shape than I
realized,” Ellison said. Alameda had initially been funded with loans “from acquaintances,” she said, and those loans were recalled a few weeks after she
arrived. (There was a staff revolt within Alameda Research over lost millions and general financial chaos, according to Michael Lewis’ Going Infinite.) Ellison
asked Bankman-Fried why he hadn’t shared the company’s shaky circumstances in the job offer. “He hadn’t known how to tell me,” she said.
</item 43>

<item 44>
Is Sam Bankman-Fried a bad ‘man’ or a good ‘boy’? Lawyers swap opening statements before first witnesses take the stand (Fortune, 2023-10-04T23:32:53+00:00)
“One year ago, it looked like the defendant was on the top of the world,” began Thane Rehn, a prosecutor for the government, in his opening statement. The
former CEO of FTX oversaw a supposedly thriving crypto exchange, jetted between international locales, and hobnobbed with celebrities like Tom Brady and Larry
David. He repeatedly emphasized to customers that their money was safe and secure.

But “all of that, all of it, was built on lies,” Rehn declared to the jury. “Behind the curtains, he was not what he appeared to be.” What followed was a
roughly 30-minute story that repeatedly emphasized how Bankman-Fried allegedly stole customer funds to facilitate his jet-setting lifestyle, donate millions to
political candidates, and finance risky bets.

The key to his alleged scheme? Alameda Research, a crypto hedge fund he also owned, argued Rehn.
</item 44>

<item 45>
The $777 million surprise: Donald Trump is getting richer (The Age, 2023-11-07T22:22:05+00:00)
40 Wall Street Trump’s valuation (2021): $US664 million, Bloomberg valuation (2023): $US270 million, New York’s valuation: No current estimate available In
valuing his flagship lower Manhattan office tower, Trump consistently ignored more conservative appraisals he’d received from professionals, New York State
argues. Trump has been accused of significantly over-valuing his flagship downtown New York property. Credit: Bloomberg For example, 40 Wall Street was
appraised by a real estate company at $US200 million in 2011 and $US220 million in 2012. Despite this, Trump valued the property in financial statements at
$US524.7 million and $US527.2 million, respectively, for those years.

Bloomberg uses a capitalisation of net income approach in coming up with an estimate. Valuations for commercial offices across the board have taken a hit in the
past 18 months amid rising interest rates and a lacklustre corporate leasing market. But 40 Wall Street has its own unique problems.
</item 45>

<item 46>
Is Sam Bankman-Fried’s defense even trying to win? (The Verge, 2023-10-04T23:02:14+00:00)
I have never seen Sam Bankman-Fried so still as he was during the prosecution’s opening statement. The characteristic leg-jiggling was absent. He barely moved
as the prosecutor listed the evidence against him: internal company files, what customers were told, the testimony of his co-conspirators and his own words.

His hair was shorn, the result of a haircut from a fellow prisoner, the Wall Street Journal reported. He wore a suit bought at a discount at Macy’s, per the
Journal; it hung on him. He appeared to have lost some weight.

“All of that was built on lies.”

Bankman-Fried, at this time last year, had a luxury lifestyle as the CEO of crypto exchange FTX, said the assistant US attorney, Thane Rehn, in the cadence of a
high schooler delivering his lines in a student play. Bankman-Fried hung out with Tom Brady. He was on magazine covers, lived in a $30 million penthouse, and
spent time with world politicians.
</item 46>

<item 47>
The FTX trial is bigger than Sam Bankman-Fried (The Verge, 2023-09-28T12:00:00+00:00)
Here are the hits:

Bankman-Fried gave interviews freely — and quickly rose to public prominence in the industry. Though FTX hadn’t been in the business as long as competing
exchanges such as Coinbase, Kraken, or Gemini, Bankman-Fried positioned himself as an important, boyish face for crypto. (At one point, Bankman-Fried told a
colleague at FTX that “I honestly think it’s negative EV [this may mean “expected value,” as in poker] for me to cut my hair. I think it’s important for people
to think I look crazy.”)

Because he was so successful at this kind of public relations, his fall from grace was another mark against an industry that was already roiled by bankruptcies
and scandals. Some additional trouble for the crypto industry is likely to come from one crucial element of the fraud trial — the part where the government must
prove intent.

The first part of proving the government’s case is pretty simple and a little boring: prosecutors must show that certain transactions took place.
</item 47>

<item 48>
Sam Bankman-Fried was a terrible boyfriend (The Verge, 2023-10-10T23:50:21+00:00)
I’ve got some shitty ex-boyfriends, but none of them made me the CEO of their sin-eater hedge fund while refusing to give me equity and bragging about how there
was a 5 percent chance they’d become the president of the United States, you know? Absolutely counting my blessings after Caroline Ellison’s first day on the
stand. I wonder how many of the nine women on the jury are doing the same.

Ellison was the head of Alameda Research, the aforementioned hedge fund, during the implosion of it and FTX. She’s already pleaded guilty to criminal charges
stemming from one of the worst romantic relationships I’ve ever heard of, and her testimony was widely anticipated before the trial. Today, that took the form
of discussing a damning spreadsheet — one she prepared for her ex and boss Sam Bankman-Fried, now the defendant in a criminal fraud trial.

Sam Bankman-Fried, the founder of failed cryptocurrency exchange FTX, is on trial for seven counts of wire fraud and conspiracy.
</item 48>

<item 49>
Sen. Robert Menendez, facing bribery charges, stumps bank CEOs by asking how much their firms paid in settlements for allegedly ripping off consumers (Fortune,
2023-12-06T21:36:17+00:00)
Research points to the fact that overdraft fees disproportionately affect Black and Hispanic customers. A 2021 study found that Hispanic Americans paid $3.1
billion in overdraft fees a year Black Americans were hit with $1.4 billion in total. Another survey found they paid double the amount of fees than White people
did.

Menendez commended Citibank’s Fraser for her company eliminating such fees in 2022 after government officials urged an end to the practice. Big banks like Citi
also face competitive pressures from fintech startups and smaller banks, like Ally Bank, that offer bank accounts without overdraft fees.

“Is it fair to say that Citi is still a profitable bank?” Menendez asked Fraser.

“Yes, Senator,” Fraser replied.

Menendez pressed her further, asking if their elimination led to wholesale changes at the bank.

“Did [removing] overdraft fees upend your business model,” Menendez continued.

“No, Senator,” Fraser answered.
</item 49>

<item 50>
Attorney general going after Jeffrey Epstein's estate says she was fired for her dogged pursuit: 'My bar license, my integrity were more important to me'
(Fortune, 2023-11-17T21:59:14+00:00)
To George, the message was clear: Bury the Epstein scandal once and for all.

“It was very professional but we did have very different values and that created a lot of contention between us throughout the course of the Epstein
investigation and other matters as well,” she said.

After George was dismissed last December, Governor Albert Bryan Jr. was clear: He was eager to put the entire scandal behind the US Virgin Islands.

“If we never mention Jeffrey Epstein again, that would be good for me,” Bryan told The St. Thomas Source. At the time, his office said George’s dismissal was
unrelated to her pursuit of JPMorgan. But Bryan later said he couldn’t have an attorney general launching lawsuits he didn’t know about. His office didn’t
respond to requests for comment.
</item 50>

<item 51>
Attorney general going after Jeffrey Epstein's estate says she was fired for her dogged pursuit: 'My bar license, my integrity were more important to me'
(Fortune, 2023-11-17T21:59:14+00:00)
Governor Bryan told her that Epstein’s lawyers would be in touch, she said. They happened to work for Kellerhals Ferguson Kroblin, according to the former
prosecutor, the same local firm that supported his gubernatorial campaign.

Erika Kellerhals, who requested the waiver on Epstein’s behalf, had hosted a $1,000-a-head fundraiser for Bryan along with partner Greg Ferguson in 2018.
Ferguson later was appointed to Bryan’s transition committee for economic regulation, according to a local press report.

Governor Bryan texted George in May 2019, she testified in a deposition, telling her to make a decision. She denied Epstein’s request.

George later testified that she thought Epstein was “flexing his political influence over or with the governor” rather than going through the usual channels.

Given Epstein’s apparent influence in Virgin Islands, who would want to rock the boat? George says she was willing to try. Around St.
</item 51>

<item 52>
Is Sam Bankman-Fried a bad ‘man’ or a good ‘boy’? Lawyers swap opening statements before first witnesses take the stand (Fortune, 2023-10-04T23:32:53+00:00)
FTX was no Ponzi scheme. It was a “very innovative, successful company.” And the business practices between the two were reasonable, he argued, claiming that
Alameda acted legally as an FTX customer, payment processor, and market maker, or financial entity that acts as a trading partner for customers looking to buy
and sell cryptocurrencies.

In an analogy he employed throughout his opening statement, he said that “working at a startup is like building a plane as you’re flying it” and that businesses
sometimes fail. In fact, he specifically pointed the finger at Ellison, the former CEO of Alameda, who, he said, did not adequately protect her hedge fund from
the inherent risk of the crypto markets.

When the walls came closing in and the aforementioned plane approached the “eye of the storm,” Bankman-Fried did not act like someone who was guilty. Rather, he
was willing to give up his personal wealth to make customers whole, Cohen argued.
</item 52>

<item 53>
In the end, the FTX trial was about the friends screwed along the way (The Verge, 2023-10-26T12:00:00+00:00)
All the co-conspirators seem oddly younger than their years, as though they got stuck in the “math camp forever” environment Bankman-Fried created for them and
simply failed to grow up.

The prosecution has made a strong case that Bankman-Fried presided over the various forms of fraud that played out at Alameda Research and FTX, orchestrating
some of it and engaging in some of it directly. In the process of making this case, there is a simultaneous drama of ruined lives playing out in the courtroom.

Everyone who loved Bankman-Fried most in the world is now caught up in the case. We have:

Adam Yedidia, Bankman-Fried’s college roommate, who testified with immunity because he was concerned he may have unknowingly worked on code that contributed to
the fraud. “I love you Sam,” he texted at one point. “I’m not going anywhere.” That was before he realized FTX had stolen customer funds — at which point, he
resigned.
</item 53>

<item 54>
The FTX trial is bigger than Sam Bankman-Fried (The Verge, 2023-09-28T12:00:00+00:00)
Whatever records the Southern District of New York has for the transactions will be shown.

“What conversations happened between him and his co-conspirators that are now cooperating against him?”

The second part is where all the drama is likely to come, says Christopher LaVigne, a litigation partner and co-chair of the cryptocurrency practice at the law
firm Withers. Prosecutors have to connect those transactions to Bankman-Fried, show that he knew what he was doing was wrong, and prove that he lied about it
anyway.

“What was he saying to his parents and his other advisors about this?” LaVigne says. “What conversations happened between him and his co-conspirators that are
now cooperating against him?”

To further establish intent, the government can use Bankman-Fried’s own words. The indictment calls Bankman-Fried’s tweets in November 2022 “false and
misleading.”

“We had him going out directly to the internet,” LaVigne says.
</item 54>

<item 55>
Sex, Signal messages, and sabotaging FTX's code: SBF execs and Bahamas roommates tell all in court (Cnbc | World Business News Leader,
2023-10-06T20:17:00+00:00)
In June 2022, he submitted a report to Bankman-Fried on Signal that showed $8 billion in customer money held in an internal database tracking the cash wired to
an Alameda account called "fiat at ftx.com" was missing. Yedidia said he and Bankman-Fried spoke about it at the pickleball court at the resort in Nassau,
Bahamas. He asked his boss if things were OK. He was concerned because it "seemed like a lot of money" from FTX customers was at risk. "Sam said, we were
bulletproof last year. We aren't bulletproof this year," Yedidia testified. Yedidia said he asked when they would be bulletproof again. Bankman-Fried said he
wasn't sure, but it may be six months to three years. Yedidia said Bankman-Fried appeared "worried or nervous," which he said was atypical.
</item 55>

<item 56>
SBF, riding high on FTX, reportedly offered $5B to Trump to cancel President re-run (TechCrunch, 2023-10-02T13:11:07+00:00)
— Ryan Selkis 🪳 (@twobitidiot) October 2, 2023

Shameful that Michael Lewis is defending SBF. “They had a great real business. If no one had cast aspersions on the business, if there hadn’t been a run on
customers deposits, they’d still be making tons of money” – Michael Lewis That's not true. They are not a bank, they're… pic.twitter.com/vRKBbgzITe — Dan Held
(@danheld) October 2, 2023

But even so, Noff is defensive: She also believes crypto is no worse than the stock market, which can also be manipulated and mishandled.

“Even when you identify corruption, I don’t think that means we don’t believe in the system in question,” she added.

Yet Lewis’s picture is a little less stark from the looks of the 60 Minutes episode.
</item 56>

<item 57>
The jury finally hears from Sam Bankman-Fried (The Verge, 2023-10-28T00:12:41+00:00)
Well, Bankman-Fried remembers it differently. See, Yedidia was just asking about Alameda’s risk profile, and Bankman-Fried wasn’t talking about insolvency at
all.

Also, when Singh and Bankman-Fried had the dramatic balcony conversation at their penthouse, it was just that Singh thought Alameda’s liabilities had gotten too
high, and FTX was spending too much money on marketing. But Bankman-Fried still thought that Alameda had more assets than liabilities, so it was all fine, and
besides, if Singh thought he was going to be better at marketing, he could take it over. It didn’t have anything to do with the money Alameda owed FTX at all.

Of course not! Bankman-Fried didn’t learn about the $8 billion liability associated with Alameda until October 2022, he said. And he learned it all by himself,
by looking at a computer database. When he found it, he was “very surprised!”
</item 57>

<item 58>
How is it still getting worse for Sam Bankman-Fried? (The Verge, 2023-10-12T23:08:14+00:00)
The defense, so far, has managed to do almost nothing in response. I don’t know if Cohen and Everdell have bad facts, a bad client, or are simply untalented
themselves (or some combination of all three?). But I do know that I haven’t yet seen any good reason to doubt the very convincing story I’m hearing from the
prosecution.
</item 58>

<item 59>
Donald Trump defrauded banks with 'fantasy' to build his real estate empire, judge rules in a major repudiation against the former president (Fortune,
2023-09-26T21:11:15+00:00)
Engoron’s ruling, in a phase of the case known as summary judgment, resolves the key claim in James’ lawsuit, but six others remain.

Engoron is slated to hold a non-jury trial starting Oct. 2 before deciding on those claims and any punishments he may impose. James is seeking $250 million in
penalties and a ban on Trump doing business in New York, his home state. The trial could last into December, Engoron has said.

Trump’s lawyers had asked the judge to throw out the case, which he denied. They contend that James wasn’t legally allowed to file the lawsuit because there
isn’t any evidence that the public was harmed by Trump’s actions. They also argued that many of the allegations in the lawsuit were barred by the statute of
limitations.

Engoron, noting that he had “emphatically rejected” those arguments earlier in the case, equated them to the “time-loop in the film ‘Groundhog Day.'”
</item 59>

<item 60>
The FTX trial is bigger than Sam Bankman-Fried (The Verge, 2023-09-28T12:00:00+00:00)
If it seems like his peer group supported him, or worse, fawned over him, that’s a real problem for the industry’s reputation.”

After FTX declared bankruptcy, Bankman-Fried went on an extensive media tour, doing interviews with The New York Times’ Andrew Ross Sorkin and Good Morning
America. Even under house arrest, he did interviews, including with The New Yorker. Bankman-Fried seemed to think that if he just explained things, everyone
would understand that what he did was a mistake, not a crime.
</item 60>

<item 61>
SBF, riding high on FTX, reportedly offered $5B to Trump to cancel President re-run (TechCrunch, 2023-10-02T13:11:07+00:00)
Come Tuesday, our eyes will be trained on the Manhattan Federal Court for the trial of Sam Bankman-Fried, the disgraced cryptocurrency entrepreneur accused of
orchestrating “one of the biggest financial frauds in American history”: the multibillion-dollar collapse of FTX, the crypto exchange he founded and led.

SBF, as he’s known, has pleaded not-guilty to some seven charges of fraud and conspiracy. But, as we wait to hear both his version and the government’s version
of what happened, there will be another tale recounting how things played out: “Going Infinite,” a book by Michael Lewis chronicling the rise and fall of SBF,
is set to debut on the first day of the trial.

The episode has fired up a lot of people, indignant at what they feel was too-easy treatment for someone who many believe brought down the whole crypto house.

60 Minutes got rightly community noted here.
</item 61>

<item 62>
The $777 million surprise: Donald Trump is getting richer (The Age, 2023-11-07T22:22:05+00:00)
Consequently, Palm Beach values the property as a business on its tax rolls. In 2021, the county assessed it at $US27.6 million, lower than comparable
residential properties. New York State argues that this appraisal is the one Trump should have been using. New York’s estimated value “was a shock to the real
estate community and anybody with any understanding of the island and its values,” said Liza Pulitzer, a real estate agent at Brown Harris Stevens and a Palm
Beach native. “It could easily fetch $US500 million or more.”

That assumes a buyer views it as a single-family residence. It’s currently not zoned for such use, though Trump is able to reside there through a loophole
designating himself an employee. Trump’s legal team engaged an expert witness who argued that a future buyer could do the same thing. And if they didn’t like
the idea of sharing their property with others, they could reduce the club to a membership of one.
</item 62>

<item 63>
Today the FTX jury suffered through a code review (The Verge, 2023-10-06T22:21:46+00:00)
Bankman-Fried and his father met with lawyers while Wang waited outside with liquidators. The US lawyers wanted the remaining FTX assets transferred to the US,
Wang said.

That is not what he did. Bankman-Fried told Wang to stall the US lawyers and transfer the funds to Bahamanian regulators, who were more likely to let him stay
in control of the company, Wang testified.

On November 16th, Wang returned to the US and on November 17th, he met with the US government. Wang hadn’t been arrested or charged; he offered to cooperate
immediately. He pled guilty to various charges a month later. Wang was clear: he was cooperating because he didn’t want to go to jail. He was hoping that his
assistance means that a sentencing judge will be lenient, he said.

This was the first full account of Alameda’s and FTX’s entanglements I heard in the trial, and it came from a co-owner of both companies.
</item 63>

<item 64>
Attorney general going after Jeffrey Epstein's estate says she was fired for her dogged pursuit: 'My bar license, my integrity were more important to me'
(Fortune, 2023-11-17T21:59:14+00:00)
George was the driving force behind three high-profile legal battles involving Epstein, the Svengali who courted a wide circle of rich and powerful men – from
Bill Gates to Prince Andrew – even after he was branded a sex offender.

On this rain-drenched Tuesday in the Caribbean, George is telling her story about those landmark cases, which reverberated like a thunderclap through the power
corridors of business and politics. Even now, four years after Epstein died by suicide in a Manhattan jail cell, it’s hard to shake the feeling that a code of
silence, a sort of omerta, hangs over his affairs here.

George, 64, is sitting inside a poolside restaurant at a flamingo-pink hotel, overlooking the rooftops of St. Thomas. It’s mid-summer in the tropics, low season
here. The place is empty.
</item 64>

<item 65>
In the end, the FTX trial was about the friends screwed along the way (The Verge, 2023-10-26T12:00:00+00:00)
The defense has struggled to shake the credibility of witnesses such as Yedidia, Wang, and Ellison

That “basically confirmed my suspicions that had been rising all day” that Bankman-Fried had purloined the funds, Sun said. He ran Bankman-Fried through
possible explanations, including a margin loan program, and explained that none of them could fit the actual situation — for instance, Alameda had borrowed more
from FTX than had ever been in the margin loan program. He said Bankman-Fried acknowledged their conversation with a “yup, yup.” “I was expecting a bigger
response, but it was very muted,” Sun said.

After that, Singh spilled the beans: Alameda had withdrawn assets that included the customer funds, Sun testified. He quit the next day. Like Yedidia, Sun
testified with immunity.

In the courtroom, we were treated to a Good Morning America appearance by Bankman-Fried on December 1st, 2022.
</item 65>

<item 66>
Is Sam Bankman-Fried a bad ‘man’ or a good ‘boy’? Lawyers swap opening statements before first witnesses take the stand (Fortune, 2023-10-04T23:32:53+00:00)
How much? Almost $100,000, he said. And was he ever able to? “Never,” he told prosecutors.

Shortly afterward, as the trial neared late afternoon, the government called Adam Yedidia to the stand. A fast-talking graduate of MIT, he and Bankman-Fried
were close friends in college, he said. And after Bankman-Fried left Jane Street, the high-frequency trading firm where the former billionaire got his start in
finance after MIT, he persuaded Yedidia to join him as a trader at Alameda and then as a developer at FTX.

When Yedidia first took the stand, Danielle Sassoon, one of the lead prosecutors, said that the college friend of Bankman-Fried had legal immunity during his
testimony. Why did he make such a deal with the government, she asked.

“I was concerned that I had unwittingly written code that contributed to a crime,” he said.
</item 66>

<item 67>
In the end, the FTX trial was about the friends screwed along the way (The Verge, 2023-10-26T12:00:00+00:00)
That was before he realized FTX had stolen customer funds — at which point, he resigned.

Gary Wang, the co-founder of FTX and Alameda Research and another college roommate. He took the stand after Yedidia and sang like a canary about the secret
privileges he’d created for Alameda in the FTX code.

Nishad Singh, a longtime family friend, who copped to what sounded an awful lot like classic embezzlement. He said he’d backdated transactions on FTX to help
create doctored balance sheets to show to investors. He pleaded guilty to six charges, including wire fraud, money laundering, and conspiracy counts around his
political donations.

Caroline Ellison, Bankman-Fried’s ex-girlfriend. She told us about the seven phony balance sheets she’d created. She was clear: Alameda took customer funds;
Bankman-Fried knew about it and even invested them against her advice.

Joe Bankman, Bankman-Fried’s father.
</item 67>

<item 68>
In the end, the FTX trial was about the friends screwed along the way (The Verge, 2023-10-26T12:00:00+00:00)
In it, Bankman-Fried tried to justify the missing funds through the margin loan program. It was such a flimsy excuse that even George Stephanopoulos could see
through it.

Did Bankman-Fried really think he could get away with it all? He must still think so, or he would not be dragging his closest companions’ names through the mud
in a jury trial. Throughout the entire prosecution’s case, the defense has struggled to shake the credibility of witnesses such as Yedidia, Wang, and Ellison.
The hits the defense made on Singh didn’t make me doubt the overall truth of his story — they just made me think that Singh was kind of self-serving and trying
to secure himself a lenient sentence.
</item 68>

<item 69>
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
</item 69>

<item 70>
Sex, Signal messages, and sabotaging FTX's code: SBF execs and Bahamas roommates tell all in court (Cnbc | World Business News Leader,
2023-10-06T20:17:00+00:00)
Sam Bankman-Fried, the founder of bankrupt cryptocurrency exchange FTX, is seen during a hearing as a U.S judge revoked his bail, at a courthouse in New York,
U.S., August 11, 2023 in this courtroom sketch. Jane Rosenberg | Reuters

$65 billion line of credit

For months, Bankman-Fried has known that Wang and Ellison, who were integral members of his personal and professional inner circles, had turned on him. Both
pleaded guilty in December and have since been cooperating with the U.S. attorney's office in Manhattan. Wang's testimony, which stretched into Friday, was
given under a cooperation agreement with the government. Ellison is expected to take the stand under a similar arrangement.

U.S.
</item 70>

<item 71>
Sam Bankman-Fried was a terrible boyfriend (The Verge, 2023-10-10T23:50:21+00:00)
FTX was a fraud “from the start,” the Securities and Exchange Commission alleges — with a “multi-billion-dollar deficiency caused by his own misappropriation of
customer funds.” Follow along for all the latest news and regular updates from the trial.

The day started off promisingly for the defense as it cross-examined Gary Wang, the chief technology officer of FTX and co-owner of both FTX and Alameda.
Christian Everdell, one of Bankman-Fried’s defense attorneys, couldn’t undo the damage of last week’s code review. But he managed to shake the rust off long
enough to make Wang sound less reliable, drowning the jury in confusing technicalities.

Last week, Wang testified that Alameda got access to a special credit line and an option to take its balance into the negative without triggering liquidation —
something he alleged other accounts at FTX didn’t get. Everdell tried to undermine this claim by talking about the spot margin program, which let users lend
each other assets for margin trading.
</item 71>

<item 72>
Sex, Signal messages, and sabotaging FTX's code: SBF execs and Bahamas roommates tell all in court (Cnbc | World Business News Leader,
2023-10-06T20:17:00+00:00)
He spoke so fast that U.S. District Judge Lewis Kaplan and the prosecutor both stopped him at points to ask that he slow his pace. Much of Wang's testimony on
Friday focused on the final days at FTX before the entire operation imploded, including reports in the media detailing Alameda's business practices and its
troubling ties to FTX. Wang said that in response to the reporting an emergency meeting was called between Bankman-Fried, Wang and Singh, to discuss shutting
down Alameda. He said they ultimately decided against such a move, because he and Bankman-Fried were aware that Alameda had no way to repay the roughly $14
billion hole in its books. Prosecutors took the jury through a series of tweets, beginning on Nov. 7. Posts came from the company blaming bank hours for slow
withdrawals, while Bankman-Fried tweeted from his personal account, assuring customers that all was fine.
</item 72>

<item 73>
Sam Altman backs teens’ startup, Google unveils the Pixel 8 and TikTok tests an ad-free tier (TechCrunch, 2023-10-07T20:15:26+00:00)
Jacquelyn has been on the ground at the Southern District of New York courthouse, listening in to the trial in the same room as Bankman-Fried, so there was lots
to talk about.

TechCrunch+

TC+ subscribers get access to in-depth commentary, analysis and surveys — which you know if you’re already a subscriber. If you’re not, consider signing up.
Here are a few highlights from this week:

Inside the SBF trial: Rebecca and Jacquelyn report on the second day of the SBF and FTX trial. The prosecution painted Bankman-Fried as someone who knowingly
committed fraud to achieve great wealth, power and influence, while the defense countered that the FTX founder acted in good faith, never meant to commit fraud
or steal and basically got in over his head.
</item 73>

<item 74>
Sam Bankman-Fried didn’t ask where the $8 billion went (The Verge, 2023-10-31T19:52:07+00:00)
But telling your side of the story opens you to a great many questions you might not want to answer on cross-examination. I have watched a lot of crosses. This
was the nastiest I think I’ve ever seen.

The charges in this case hinge on conspiracy and intentional deceit. Just losing $8 billion is not a crime, though it is very embarrassing. (Even losing $900
million is very embarrassing because people will make jokes about it forever!) But if Bankman-Fried lied to customers and lenders about what he was doing and
how safe FTX was, that’s a crime.

Establishing that would have been enough, but Sassoon also managed to get in some flourishes about Bankman-Fried’s relationships to Bahamian power. For
instance, she asked him if he’d made comments about paying off the Bahamian national debt. (You will be shocked, shocked to discover he didn’t recall.)
</item 74>

<item 75>
SBF’s trial starts soon, but how did he — and FTX — get here? (TechCrunch, 2023-10-01T14:00:29+00:00)
He could face up to 115 years in jail if convicted on all charges.

The crypto industry as a whole suffered from FTX’s collapse, which was the first of many. BlockFi filed for Chapter 11 in November 2022, as did Genesis Global
Trading in January.

Where we are today

Bankman-Fried will be represented by Cohen & Gresser, and Mark Cohen, a high-profile defense attorney and former federal prosecutor, will be the lead attorney.
If that name sounds familiar, it might be because he also represented Ghislaine Maxwell in her sex trafficking trial related to Jeffrey Epstein. He requested an
early release for Bankman-Fried but was denied.

With the trial beginning, we’re witnessing how FTX’s story ends. But what’s on our mind is what happens to the investors and creditors affected by the collapse?
And what happens to the billions in crypto assets tied up in legal proceedings?
</item 75>

<item 76>
Sex, Signal messages, and sabotaging FTX's code: SBF execs and Bahamas roommates tell all in court (Cnbc | World Business News Leader,
2023-10-06T20:17:00+00:00)
"FTX defrauded all its customers," he said.

Matt Huang, co-founder of Paradigm Operations LP, right, arrives at court in New York, US, on Thursday, Oct. 5, 2023. Former FTX Co-Founder Sam Bankman-Fried is
charged with seven counts of fraud and money laundering following the collapse of his cryptocurrency empire last year. Photographer: Yuki Iwamura/Bloomberg via
Getty Images Yuki Iwamura | Bloomberg | Getty Images

Investment to zero

The third witness to take the stand was Matt Huang, co-founder and managing partner of Paradigm, a crypto venture capital firm that invested over $275 million
in FTX. That stake was wiped out. Huang testified about his firm's due diligence on FTX, and he told the court that Bankman-Fried assured him that funds would
be used for FTX and not Alameda.
</item 76>

<item 77>
Is Sam Bankman-Fried a bad ‘man’ or a good ‘boy’? Lawyers swap opening statements before first witnesses take the stand (Fortune, 2023-10-04T23:32:53+00:00)
“You will see the full picture.”

…or a well-meaning founder?

But Bankman-Fried, whose cheekbones were more prominent after spending about seven weeks in a Brooklyn prison, was no liar, according to Mark Cohen, one of his
lawyers. “Sam didn’t defraud anyone,” he said early on in his opening statement.

What the jury will see is a nerdy startup founder who acted in “good faith,” not the prosecution’s “cartoon of a villain.” (Cohen repeatedly harped on
Bankman-Fried’s allegedly good-faith actions throughout his address to the jury.)

Alameda was not subterranean or shady. It was a successful hedge fund, he said. FTX was no Ponzi scheme. It was a “very innovative, successful company.”
</item 77>

<item 78>
In the end, the FTX trial was about the friends screwed along the way (The Verge, 2023-10-26T12:00:00+00:00)
Sure, Sam Bankman-Fried’s trial has revealed that FTX was basically a seething mass of scams. But it has also revealed how Bankman-Fried blew up the lives of
the people who are closest to him.

Of course everyone who had money trapped on the FTX exchange when it collapsed — as the result of Bankman-Fried’s trading firm Alameda Research purloining its
customers’ funds — had their lives altered. Even if they are made whole by the bankruptcy proceedings, that’s still money that they should have had access to at
any time they wanted it. That may mean houses that weren’t purchased, medical procedures that were left undone, and life savings lost.

There is a simultaneous drama of ruined lives playing out in the courtroom

Bankman-Fried is charged with seven counts: two counts of wire fraud and five conspiracy charges. As we near the end of the prosecution’s case, I have been
struck by how bizarre it all is.
</item 78>

<item 79>
The $777 million surprise: Donald Trump is getting richer (The Age, 2023-11-07T22:22:05+00:00)
But it’s also likely that the association with Trump would turn off some buyers. Trump Park Avenue Trump’s valuation (2021): $US90.9 million, Bloomberg
valuation (2023): $US86.4 million, New York’s valuation (2021): $US80 million The residential condo tower on Manhattan’s Upper East Side, formerly the Hotel
Delmonico, isn’t one of Trump’s best-known buildings, but it’s been the source of some significant asset inflations, according to the prosecution.

Its value to Trump mostly stems from unsold condo units that are owned by the Trump Organisation and rented out. A varying number have been rent-stabilised,
meaning tenants pay below market rates. Typically, these apartments are valued at a discount because tenants can stay indefinitely, sometimes even passing them
on to children. In 2010, 12 rent-stabilised apartments owned by Trump were valued at an average of $US62,500 each in an appraisal provided by a real estate
company.
</item 79>

<item 80>
Sen. Robert Menendez, facing bribery charges, stumps bank CEOs by asking how much their firms paid in settlements for allegedly ripping off consumers (Fortune,
2023-12-06T21:36:17+00:00)
Menendez pleaded not guilty.

The Consumer Financial Protection Bureau is facing legal challenges of its own. The watchdog, created in 2011 in the wake of the 2008 Financial Crisis, is
facing a Supreme Court case that could determine its future. The Community Financial Services Association of America, a trade organization that represents
payday lenders, alleges the CFPB is unconstitutional because it is not subject to annual appropriations from Congress.

“The lawsuit currently before the Supreme Court over the CFPB’s funding structure has the potential to upend every rule, guidance and order the CFPB has ever
issued, tossing over a decade of consumer protection law out of the window,” Menendez said during the hearing to defend the CFPB. “That’s not just harmful for
consumers. I think it’s dangerous to the financial system.”

The annual Senate hearing featured eight executives, including the four Menendez questioned, from the biggest financial institutions.
</item 80>

<item 81>
Sen. Robert Menendez, facing bribery charges, stumps bank CEOs by asking how much their firms paid in settlements for allegedly ripping off consumers (Fortune,
2023-12-06T21:36:17+00:00)
“No, Senator,” Fraser answered. “We work hard to protect our customers and make sure that they don’t fall into overdraft.”

Menendez used this line of questioning to encourage Scharff, Dimon, and Moynihan to learn from Fraser and Citigroup. “I suggest you call Mr. Fraser after this
hearing to figure out how you can still be able to eliminate the fees in their entirety and still run a profitable bank,” Menendez urged Scharff, Moynihan, and
Dimon.

The other banks have made some steps to ease overdraft fees but haven’t done away with them completely. In 2021, JPMorgan Chase eliminated fees for overdrafts
that were under $50. The new policy still led to an increase in revenue from overdraft fees, which rose 3% in 2022, a year after the policy was implemented,
according to Bloomberg.
</item 81>

<item 82>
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
</item 82>

<item 83>
The $777 million surprise: Donald Trump is getting richer (The Age, 2023-11-07T22:22:05+00:00)
But 40 Wall Street has its own unique problems. Tenant departures meant occupancy slid to 77 per cent in June, down from 98 per cent in 2015. Its net operating
income is only 61 per cent of what was projected by underwriters. Loading “There’s not a lot of leasing velocity down there,” said Albert Sultan, a broker at
Kassin Sabbagh Realty. The financial district used to offer a lower cost for tenants, but with Midtown rents declining, “there’s no reason to go downtown.” The
property is also subject to a ground lease that resets in 2032 at either 6 per cent of the land value or 85 per cent of its rent in the prior year. Based on
current rent, that means the ground lease would jump to $US30 million from about $US2.6 million now.
</item 83>

<item 84>
The $777 million surprise: Donald Trump is getting richer (The Age, 2023-11-07T22:22:05+00:00)
A better comparison would be a 9450-square-foot penthouse in Olympic Tower, five blocks south on Fifth Avenue, which has been on and off the market for $US35
million since 2016. Then there’s Carl Icahn’s 14,000-square-foot penthouse at Museum Tower on West 53rd Street. It was listed for $US35 million in 2019 before
he attempted to split the space and sell it as two separate apartments. Both were eventually delisted.

It’s possible Trump would get a higher price because of his name. “There would be a Trump premium because the person that would want that property is likely to
be a Trump supporter,” Beracha said. But it’s also likely that the association with Trump would turn off some buyers.
</item 84>

<item 85>
Sen. Robert Menendez, facing bribery charges, stumps bank CEOs by asking how much their firms paid in settlements for allegedly ripping off consumers (Fortune,
2023-12-06T21:36:17+00:00)
Though the executives didn’t know the answer, the numbers are large, even for top Wall Street firms: $360 million for JPMorgan Chase, $819 million for Bank of
America, $1 billion for Citigroup, and “over $2 billion” for Wells Fargo. All in all, it amounts to nearly $4 billion.

“It’s amazing you don’t know the number because they’re not small in nature,” Menendez said. “It’s over $4 billion returned to hardworking consumers in the past
dozen years.”

Menendez’s own adherence to the law happens to also be in question. In September, the Justice Department charged him and his wife Nadine with accepting bribes
and allegedly using his Senate seat to improperly aid the Egyptian government. A raid of Menendez’s house turned up $100,000 in gold bars and bundles of cash
stuffed into jacket pockets. Menendez pleaded not guilty.

The Consumer Financial Protection Bureau is facing legal challenges of its own.
</item 85>

<item 86>
Is Sam Bankman-Fried a bad ‘man’ or a good ‘boy’? Lawyers swap opening statements before first witnesses take the stand (Fortune, 2023-10-04T23:32:53+00:00)
“I was concerned that I had unwittingly written code that contributed to a crime,” he said.

Soon, however, the clock neared 4:30 p.m., and court adjourned for the day. Yedidia will continue his testimony on Thursday, followed by Matt Huang, a former
partner at the high-powered venture capital firm Sequoia Capital, and then Gary Wang, a key Bankman-Fried lieutenant and one of the government’s star witnesses.
</item 86>

<item 87>
Is Sam Bankman-Fried a bad ‘man’ or a good ‘boy’? Lawyers swap opening statements before first witnesses take the stand (Fortune, 2023-10-04T23:32:53+00:00)
Who is Sam Bankman-Fried, the former CEO of crypto exchange FTX? Is he a liar and a fraud? Or did he act in good faith, and like many a startup founder, fly too
close to the sun?

That answer ultimately lies with the jury, which was selected on Wednesday morning before lawyers for the government and then Bankman-Fried swapped two very
different stories of the former crypto mogul’s sudden rise and almost instantaneous fall.

Here’s what happened on the second day of the trial, which featured pointed allegations, a friend from MIT, and an audience replete with big names, including
Bankman-Fried’s professorial parents and Damian Williams, U.S. attorney for the Southern District of New York.

A conscious criminal…

The prosecution’s account of the alleged crimes by Bankman-Fried, who spent most of his day in court staring into a laptop while seated between his two
attorneys, featured a study in contrasts.
</item 87>

<item 88>
The FTX trial is bigger than Sam Bankman-Fried (The Verge, 2023-09-28T12:00:00+00:00)
“We had him going out directly to the internet,” LaVigne says. If he wrote things on Twitter or said things in interviews that weren’t true, that’s more fodder
for the government’s case. “They can point to that and say, ‘This is what he said, this is what actually happened.’”

Other evidence may include Signal messages and testimony from co-conspirators who plead guilty to their own charges. Alameda Research CEO Caroline Ellison, who
was also sometimes Bankman-Fried’s girlfriend, may play an important role — Bankman-Fried leaked her diaries to The New York Times and was consequently jailed
for witness tampering. The government has indicated FTX co-founder Gary Wang and engineering head Nishad Singh will also be among the witnesses called to give
testimony about Bankman-Fried.

Bankman-Fried’s defense can also introduce risks for people who dealt with him

There may be testimony from lenders, venture capitalists, and customers in order to establish the basis for some charges.
</item 88>

<item 89>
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
</item 89>

<item 90>
How is it still getting worse for Sam Bankman-Fried? (The Verge, 2023-10-12T23:08:14+00:00)
Prosecutor Danielle Sassoon had run an effective direct examination, creating an easy-to-follow narrative. By contrast, Cohen appeared to be bumbling around,
taking up one topic only to abruptly pivot. Sure, we’re still in the prosecution’s case, but Cohen had all night to prepare his lines of questioning.

Apparently, Alameda had a problem with retaining accountants

We established that Bankman-Fried had a much larger appetite for risk than Ellison. I thought perhaps it might be building to something, but this line of
questioning was quickly dropped. We established that Bankman-Fried and Ellison reacted differently to stress, and that they also had different approaches to
media: namely, that Ellison avoided it while Bankman-Fried sought it out. Okay?

We discovered that there was one accountant at Alameda in 2021, and two more junior accountants were hired in 2022. Apparently, Alameda had a problem with
retaining accountants, which didn’t surprise me much; CEOs generally don’t do the balance sheets for their companies.
</item 90>

<item 91>
Is Sam Bankman-Fried a bad ‘man’ or a good ‘boy’? Lawyers swap opening statements before first witnesses take the stand (Fortune, 2023-10-04T23:32:53+00:00)
Alameda Research, a crypto hedge fund he also owned, argued Rehn. Using Caroline Ellison, his on-again off-again girlfriend and the CEO of Alameda, as a front,
Bankman-Fried had “secret access” to customer money—both cash and crypto—the government claimed.

Moreover, Bankman-Fried allegedly directed employees to conceal the flow of money into FTX’s coffers and forged financial documents distributed to lenders and
investors. “The defendant lied to the world,” Rehn alleged.

And who was this defendant? Not a crypto “boy” genius, as so many in the media (Fortune included) have written, but a “man” who “stole billions of dollars from
thousands of victims,” Rehn said. “You will see the full picture.”

…or a well-meaning founder?
</item 91>

<item 92>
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
</item 92>

<item 93>
Attorney general going after Jeffrey Epstein's estate says she was fired for her dogged pursuit: 'My bar license, my integrity were more important to me'
(Fortune, 2023-11-17T21:59:14+00:00)
George says she was willing to try. Around St. Thomas, she has a reputation as a straightshooter. The former public-corruption attorney stops short of pointing
to official wrongdoing. But on this sticky August day, in her gold-buttoned blazer, she makes clear that she, for one, wouldn’t tolerate it.

“If I have to lose my job to avoid being part of a conspiracy to cover something up, I would do it,” George says. “My bar license, my integrity were more
important to me. I wasn’t going to compromise that.”

When Epstein was found dead a few months later in his cramped Manhattan jail cell, George saw an opening. Epstein had quietly set up a trust in the Virgin
Islands as a repository of his personal fortune, valued at $577 million at the time of his death. George decided to go after the estate and those who might have
helped Epstein.
</item 93>

<item 94>
Sex, Signal messages, and sabotaging FTX's code: SBF execs and Bahamas roommates tell all in court (Cnbc | World Business News Leader,
2023-10-06T20:17:00+00:00)
Zoom In Icon Arrows pointing outwards Exhibit from the prosecution shows Signal thread called "People of the House," referring to Bankman-Fried's $35 million
penthouse, where many employees lived. Source: SDNY

In terms of who was paying the rent, Yedidia recalled Bankman-Fried saying he "assumed it's just Alameda paying for it in the end." Yedidia said Bankman-Fried
had told him, before he began working in the Bahamas in 2019, that he and Ellison had sex. Bankman-Fried asked Yedidia if it was a good idea for them to date,
to which Yedidia said no. Bankman-Fried responded by saying he was expecting that answer. One of Yedidia's responsibilities was fixing the bug in the code that
gave Alameda preferential treatment.
</item 94>

<item 95>
Sex, Signal messages, and sabotaging FTX's code: SBF execs and Bahamas roommates tell all in court (Cnbc | World Business News Leader,
2023-10-06T20:17:00+00:00)
"Yes," responded Wang. He said that his crimes, including wire and commodities fraud, were carried out with the help of Bankman-Fried, FTX ex-engineering head
Nishad Singh and Caroline Ellison, who ran sister hedge fund Alameda Research and had been Bankman-Fried's girlfriend. "Mr. Wang, do you see any of the people
you committed those crimes with in the courtroom today?" Roos continued. Wang, dressed in an oversized and wrinkled suit with a red tie and glasses, awkwardly
stood up and looked around the courtroom before responding, "Yes." "Who do you see?" asked Roos. "Sam Bankman-Fried," he said. The trial, set to last six weeks,
will resume on Tuesday with key testimony expected from Ellison, who is considered the prosecution's star witness, having already pleaded guilty to multiple
charges.
</item 95>

<item 96>
Sex, Signal messages, and sabotaging FTX's code: SBF execs and Bahamas roommates tell all in court (Cnbc | World Business News Leader,
2023-10-06T20:17:00+00:00)
Ellison is expected to take the stand under a similar arrangement.

U.S. District Judge Lewis Kaplan presides as Gary Wang testifies during the fraud trial of Sam Bankman-Fried over the collapse of FTX, the bankrupt
cryptocurrency exchange, at Federal Court in New York City, U.S., October 6, 2023 in this courtroom sketch. Jane Rosenberg | Reuters

Born in China, Wang moved to the U.S. at age 7, and grew up in Minnesota before going to the Massachusetts Institute of Technology to study math and computer
science. He worked at Google after college. Wang, who first met Bankman-Fried during high school at a summer camp, owned 10% of Alameda, while his boss owned
the other 90%. Wang told the court about the advantages that Alameda received by having code baked into FTX's software that allowed special access to the crypto
exchange.
</item 96>

<item 97>
The $777 million surprise: Donald Trump is getting richer (The Age, 2023-11-07T22:22:05+00:00)
The following year, Trump valued them at $US4.1 million each — more than 65 times greater. Trump has continued to value stabilised apartments in the building at
market rates, including in his 2021 statement of financial condition. Rent-stabilised units “with a positive cash flow are often valued at 15-25 cents a dollar
of the open market value, versus single digits for negative cash flow,” said Jonathan Miller, president of appraiser Miller Samuel. Still, Trump’s optimism was
shown to be at least partially justified. By 2021, only five of the 12 apartments remained rent stabilised. The prosecution also claims two additional
non-stabilised apartments in the building were overvalued because Trump ignored an option his daughter, Ivanka Trump, had to buy them at a price lower than the
market value he used.
</item 97>

<item 98>
Donald Trump defrauded banks with 'fantasy' to build his real estate empire, judge rules in a major repudiation against the former president (Fortune,
2023-09-26T21:11:15+00:00)
The company was fined $1.6 million. One of the executives, Trump’s longtime finance chief Allen Weisselberg, pleaded guilty and served five months in jail. He
is a defendant in James’ lawsuit and gave sworn deposition testimony for the case in May.

James’ lawsuit does not carry the potential of prison time, but could complicate his ability to transact real estate deals. It could also stain his legacy as a
developer.

James has asked Engoron to ban Trump and his three eldest children from ever again running a company based New York. She also wants Trump and the Trump
Organization barred from entering into commercial real estate acquisitions for five years, among other sanctions. The $250 million in penalties she is seeking
is the estimated worth of benefits derived from the alleged fraud, she said.
</item 98>

<item 99>
Donald Trump defrauded banks with 'fantasy' to build his real estate empire, judge rules in a major repudiation against the former president (Fortune,
2023-09-26T21:11:15+00:00)
James, who campaigned for office as a Trump critic and watchdog, started scrutinizing his business practices in March 2019 after his former personal lawyer
Michael Cohen testified to Congress that Trump exaggerated his wealth on financial statements provided to Deutsche Bank while trying to obtain financing to buy
the NFL’s Buffalo Bills.

James’ office previously sued Trump for misusing his own charitable foundation to further his political and business interests. Trump was ordered to pay $2
million to an array of charities as a fine and the charity, the Trump Foundation, was shut down.
</item 99>

<item 100>
Sex, Signal messages, and sabotaging FTX's code: SBF execs and Bahamas roommates tell all in court (Cnbc | World Business News Leader,
2023-10-06T20:17:00+00:00)
That was all done by Bankman-Fried, he testified. In early 2020, Wang said he discovered for the first time Alameda's negative balance exceeded FTX's revenue,
an indication that Alameda was taking customer funds. Wang said he brought this to Bankman-Fried's attention several times. In late 2021, Wang discovered
Alameda had withdrawn $3 billion from its $65 billion line of credit. Wang's compensation was a base salary of $200,000 per year plus stock. He owned roughly
17% of FTX. Even though they were co-founders, "ultimately it was Sam's decision to make" when there were disagreements, he said.
</item 100>
=== END ITEM id=2d69d04f16b6d49c ===
