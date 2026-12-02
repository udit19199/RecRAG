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

=== ITEM id=d17eb42520982f88 ===
Gold sentences and facts:
Sentence 0: The highly anticipated criminal trial for Sam Bankman-Fried, former CEO of bankrupt crypto exchange FTX, started Tuesday to determine whether he’s guilty of seven counts of fraud and conspiracy.
  Fact 0.0: The highly anticipated criminal trial for Sam Bankman-Fried started on a Tuesday.
  Fact 0.1: Sam Bankman-Fried is the former CEO of bankrupt crypto exchange FTX.
  Fact 0.2: The criminal trial is to determine whether Sam Bankman-Fried is guilty of seven counts of fraud and conspiracy.
Sentence 1: Bankman-Fried was even compared to Warren Buffet and many called him the white horse of crypto (TechCrunch never did, for what it’s worth).
  Fact 1.0: Bankman-Fried was compared to Warren Buffett.
  Fact 1.1: Many people called Bankman-Fried the white horse of crypto.
  Fact 1.2: TechCrunch never called Bankman-Fried the white horse of crypto.
Sentence 2: He was the richest person in the world under 30 [and] he was going to spend it to save humanity from extinction,” he said.
  Fact 2.0: Bankman-Fried was the richest person in the world under 30.
  Fact 2.1: Bankman-Fried said he was going to spend his wealth to save humanity from extinction.
Sentence 3: The prosecution painted Bankman-Fried as someone who knowingly committed fraud to achieve great wealth, power and influence, while the defense countered that the FTX founder acted in good faith, never meant to commit fraud or steal and basically got in over his head.
  Fact 3.0: The prosecution painted Bankman-Fried as someone who knowingly committed fraud to achieve great wealth, power and influence.
  Fact 3.1: The defense countered that the FTX founder acted in good faith.
  Fact 3.2: The defense countered that the FTX founder never meant to commit fraud or steal.
  Fact 3.3: The defense countered that the FTX founder basically got in over his head.

Retrieved items:
<item 1>
Sam Altman backs teens’ startup, Google unveils the Pixel 8 and TikTok tests an ad-free tier (TechCrunch, 2023-10-07T20:15:26+00:00)
Jacquelyn has been on the ground at the Southern District of New York courthouse, listening in to the trial in the same room as Bankman-Fried, so there was lots
to talk about.

TechCrunch+

TC+ subscribers get access to in-depth commentary, analysis and surveys — which you know if you’re already a subscriber. If you’re not, consider signing up.
Here are a few highlights from this week:

Inside the SBF trial: Rebecca and Jacquelyn report on the second day of the SBF and FTX trial. The prosecution painted Bankman-Fried as someone who knowingly
committed fraud to achieve great wealth, power and influence, while the defense countered that the FTX founder acted in good faith, never meant to commit fraud
or steal and basically got in over his head.
</item 1>

<item 2>
Sex, Signal messages, and sabotaging FTX's code: SBF execs and Bahamas roommates tell all in court (Cnbc | World Business News Leader,
2023-10-06T20:17:00+00:00)
Ellison is expected to take the stand under a similar arrangement.

U.S. District Judge Lewis Kaplan presides as Gary Wang testifies during the fraud trial of Sam Bankman-Fried over the collapse of FTX, the bankrupt
cryptocurrency exchange, at Federal Court in New York City, U.S., October 6, 2023 in this courtroom sketch. Jane Rosenberg | Reuters

Born in China, Wang moved to the U.S. at age 7, and grew up in Minnesota before going to the Massachusetts Institute of Technology to study math and computer
science. He worked at Google after college. Wang, who first met Bankman-Fried during high school at a summer camp, owned 10% of Alameda, while his boss owned
the other 90%. Wang told the court about the advantages that Alameda received by having code baked into FTX's software that allowed special access to the crypto
exchange.
</item 2>

<item 3>
Graph query row:
article: SBF Trial: The latest updates from the FTX collapse’s courtroom drama
published_on: 2023-10-06T17:22:02+00:00
publisher: TechCrunch
</item 3>

<item 4>
SBF, riding high on FTX, reportedly offered $5B to Trump to cancel President re-run (TechCrunch, 2023-10-02T13:11:07+00:00)
Come Tuesday, our eyes will be trained on the Manhattan Federal Court for the trial of Sam Bankman-Fried, the disgraced cryptocurrency entrepreneur accused of
orchestrating “one of the biggest financial frauds in American history”: the multibillion-dollar collapse of FTX, the crypto exchange he founded and led.

SBF, as he’s known, has pleaded not-guilty to some seven charges of fraud and conspiracy. But, as we wait to hear both his version and the government’s version
of what happened, there will be another tale recounting how things played out: “Going Infinite,” a book by Michael Lewis chronicling the rise and fall of SBF,
is set to debut on the first day of the trial.

The episode has fired up a lot of people, indignant at what they feel was too-easy treatment for someone who many believe brought down the whole crypto house.

60 Minutes got rightly community noted here.
</item 4>

<item 5>
SBF’s trial starts soon, but how did he — and FTX — get here? (TechCrunch, 2023-10-01T14:00:29+00:00)
U.S. Attorney Damian Williams called Bankman-Fried’s alleged crimes “one of the biggest financial frauds in American history,” in a press conference.

The aftermath

FTX co-founder and former CTO Gary Wang, and Alameda Research’s former CEO, Caroline Ellison, both pleaded guilty in December 2022 to federal criminal charges
in relation to the FTX collapse. They’re also facing civil penalties from the U.S. Securities and Exchange Commission (SEC) and Commodity Futures Trading
Commission (CFTC) alongside the criminal charges. Wang and Ellison plan to cooperate with prosecutors and will be major witnesses in the trial, given their
close ties to Bankman-Fried, FTX and Alameda.

In January, Bankman-Fried pleaded not guilty to all counts, which include wire fraud, conspiracy to commit money laundering and conspiracy to misuse customer
funds. He could face up to 115 years in jail if convicted on all charges.
</item 5>

<item 6>
In the end, the FTX trial was about the friends screwed along the way (The Verge, 2023-10-26T12:00:00+00:00)
The general sense I got, from the testimony of Bankman-Fried’s former friends, was that things just kept escalating

During Yedidia’s testimony, we were shown a photograph in court: former President Bill Clinton and former Prime Minister Tony Blair onstage in suits next to
Bankman-Fried, in a rumpled T-shirt and cargo shorts. Sure, dressing down is a staple of Silicon Valley startup culture — and a sign of its swagger. The defense
counsel tried to elicit testimony from Yedidia that the cargo shorts were evidence of Bankman-Fried’s humility, but the photograph seemed to signify just the
opposite: that the man in cargo shorts is so important, he doesn’t need to dress up, even to meet former world leaders.

Now, in court, Bankman-Fried is wearing a suit.

In 2019, just months after FTX was founded, Wang oversaw code called “allow_negative” that let Alameda Research avoid being liquidated by FTX’s risk management.
It was turned on in July.
</item 6>

<item 7>
Is Sam Bankman-Fried a bad ‘man’ or a good ‘boy’? Lawyers swap opening statements before first witnesses take the stand (Fortune, 2023-10-04T23:32:53+00:00)
“One year ago, it looked like the defendant was on the top of the world,” began Thane Rehn, a prosecutor for the government, in his opening statement. The
former CEO of FTX oversaw a supposedly thriving crypto exchange, jetted between international locales, and hobnobbed with celebrities like Tom Brady and Larry
David. He repeatedly emphasized to customers that their money was safe and secure.

But “all of that, all of it, was built on lies,” Rehn declared to the jury. “Behind the curtains, he was not what he appeared to be.” What followed was a
roughly 30-minute story that repeatedly emphasized how Bankman-Fried allegedly stole customer funds to facilitate his jet-setting lifestyle, donate millions to
political candidates, and finance risky bets.

The key to his alleged scheme? Alameda Research, a crypto hedge fund he also owned, argued Rehn.
</item 7>

<item 8>
Is Sam Bankman-Fried a bad ‘man’ or a good ‘boy’? Lawyers swap opening statements before first witnesses take the stand (Fortune, 2023-10-04T23:32:53+00:00)
Alameda Research, a crypto hedge fund he also owned, argued Rehn. Using Caroline Ellison, his on-again off-again girlfriend and the CEO of Alameda, as a front,
Bankman-Fried had “secret access” to customer money—both cash and crypto—the government claimed.

Moreover, Bankman-Fried allegedly directed employees to conceal the flow of money into FTX’s coffers and forged financial documents distributed to lenders and
investors. “The defendant lied to the world,” Rehn alleged.

And who was this defendant? Not a crypto “boy” genius, as so many in the media (Fortune included) have written, but a “man” who “stole billions of dollars from
thousands of victims,” Rehn said. “You will see the full picture.”

…or a well-meaning founder?
</item 8>

<item 9>
In the end, the FTX trial was about the friends screwed along the way (The Verge, 2023-10-26T12:00:00+00:00)
All the co-conspirators seem oddly younger than their years, as though they got stuck in the “math camp forever” environment Bankman-Fried created for them and
simply failed to grow up.

The prosecution has made a strong case that Bankman-Fried presided over the various forms of fraud that played out at Alameda Research and FTX, orchestrating
some of it and engaging in some of it directly. In the process of making this case, there is a simultaneous drama of ruined lives playing out in the courtroom.

Everyone who loved Bankman-Fried most in the world is now caught up in the case. We have:

Adam Yedidia, Bankman-Fried’s college roommate, who testified with immunity because he was concerned he may have unknowingly worked on code that contributed to
the fraud. “I love you Sam,” he texted at one point. “I’m not going anywhere.” That was before he realized FTX had stolen customer funds — at which point, he
resigned.
</item 9>

<item 10>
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
</item 10>
=== END ITEM id=d17eb42520982f88 ===

=== ITEM id=329b9e5ab49177c8 ===
Gold sentences and facts:
Sentence 0: He wrote they were “suffering the brutal death of our romantic fantasies, the burning away of the idealistic illusion of the perfect marriage and the perfect family.
  Fact 0.0: He wrote that they were suffering the brutal death of their romantic fantasies
  Fact 0.1: He wrote that they were suffering the burning away of the idealistic illusion of the perfect marriage
  Fact 0.2: He wrote that they were suffering the burning away of the idealistic illusion of the perfect family
Sentence 1: "I sucked at being a husband, I was horrible at it," he told Billboard of his first marriage to Sandy Maul, which ended with a messy divorce in 2000.
  Fact 1.0: He said he sucked at being a husband
  Fact 1.1: He said he was horrible at being a husband
  Fact 1.2: He told Billboard about his first marriage, to Sandy Maul
  Fact 1.3: His first marriage to Sandy Maul ended with a messy divorce
  Fact 1.4: His first marriage to Sandy Maul ended in 2000

Retrieved items:
<item 1>
Jada Pinkett Smith reveals why she and Will Smith never signed a prenup (The Independent - Life and Style, 2023-10-16T15:48:10+00:00)
During an interview with Hoda Kotb for Today, which aired on 13 October, the actor confirmed that she and her partner have been living “completely separate
lives” for the past seven years. However, according to Jada, their choice to live in separate homes doesn’t mean that they’ll be getting divorced anytime soon.

“I made a promise that there will never be a reason for us to get a divorce,” she said. “We will work through whatever. And I just haven’t been able to break
that promise.”

When asked why she and Will didn’t “just amicably divorce,” Jada simply replied: “We don’t want to.”

She then explained how her family shaped that decision, as she and the King Richard star share two children - Jaden, 25, and Willow, 22. Will also has a
30-year-old son, Trey, who he shares with ex-wife Sheree Zampino. “We love our family and we love each other.
</item 1>

<item 2>
Jada Pinkett Smith and Will Smith have been separated since 2016 - when should couples just get divorced? (The Independent - Life and Style,
2023-10-16T13:41:30+00:00)
Will Smith y Jada Pinkett Smith (Getty Images)

According to Lucas, some of the controversy surrounding Will and Jada’s relationship ties back to the 2022 Academy Awards - when the King Richard star jumped
onto the stage and struck Rock across the face after the comedian made a joke about Jada’s shaved head, which is a result of her alopecia. “Keep my wife’s name
out of your f***ing mouth,” Will yelled. Now that it’s been revealed the couple was separated at the time, Lucas questioned Will’s behaviour and word choice
during the awards ceremony.

“That’s a weird reaction to have somebody who you’ve been broken up with for six years, you know? So, were they really broken up or is Jada saying that as an
attention-seeking thing?” he asked.

However, Winter still believes the controversial incident speaks different volumes about the work Will has put into his relationship.
</item 2>

<item 3>
Jada Pinkett Smith and Will Smith have been separated since 2016 - when should couples just get divorced? (The Independent - Life and Style,
2023-10-16T13:41:30+00:00)
“It’s an LAT partnership, meaning ‘living apart together,’” Winter said. “While everybody is at a different point as to why they are doing this, the centre
point is the same: the preservation of the partnership is paramount. Separations can also be beneficial if both individuals are working on themselves and have
the mutual goal of reuniting, or making their relationship better. However, that doesn’t necessarily mean that their improved relationship will result in them
living together again.”

On the other hand, dating coach Jacob Lucas - who’s based in the UK - acknowledged that not all separations end in resolutions. When couples opt not to live
together anymore, it could create an emotional disconnect between them. If a lack of connection occurred before couples separated, that separation doesn’t
necessarily make the issues go away. In fact, Lucas believes that in these situations, couples could also be avoiding the inevitable breakup for the sake of
comfortability.
</item 3>

<item 4>
Country music couples Tim McGraw, Faith Hill and Garth Brooks, Trisha Yearwood share tips to lasting marriages (FOX News - Entertainment,
2023-11-27T11:00:44+00:00)
The Stapletons share five children , three of them boys under 6.

CHRIS STAPLETON CHOSE TO GET SOBER WITHOUT REHAB: 'I GOT INTO A DRINKING CONTEST WITH MYSELF... AND I LOST'

Martina McBride and John McBride

After more than three decades together, country star Martina McBride and her husband John McBride are still head over heels for one another.

The "Valentine" singer and sound engineer have been married for 35 years. McBride honored her husband earlier this year on their milestone anniversary.

"We made it to 35 years! Thirty. Five. Years. Wow. This guy makes me laugh every day and he’s a great dad to our 3 girls. He is a friend to many. But he’s my
best friend. Love you John," she penned on Instagram.

The couple owns Blackbird Studios in Nashville together, opening it in 2002.
</item 4>

<item 5>
Jada Pinkett Smith and Will Smith have been separated since 2016 - when should couples just get divorced? (The Independent - Life and Style,
2023-10-16T13:41:30+00:00)
Outsiders are now aware that Jada and Will have been separated since 2016, but the timeline of her relationship with Alsina is still fuzzy. Indeed, the terms of
Will and Jada’s separation are still unknown to the public and in some cases, having separate relationships can give couples the clarity they need about their
marriage.

“What’s pivotal here is, what was the agreement? Did we agree to separate to work on ourselves for the purpose of coming back together again?” Winter said. “Did
we agree to separate and just be alone for a while and not have that discussion? And in the second case, if you have an affair, sometimes it can bring you back
to the original person. You can get whatever you need to achieve or gain a different perspective, allowing you to decide if you want to come back or leave for
good.”
</item 5>

<item 6>
Country music couples Tim McGraw, Faith Hill and Garth Brooks, Trisha Yearwood share tips to lasting marriages (FOX News - Entertainment,
2023-11-27T11:00:44+00:00)
GARTH BROOKS ‘DECLINED’ TRISHA YEARWOOD OFFER TO OFFICIALLY TAKE HIS LAST NAME: ‘TRADITION DOESN’T COUNT HERE'

Garth Brooks and Trisha Yearwood

Country power couple Garth Brooks and Trisha Yearwood have been candid about their nearly 20-year union.

The pair married in 2005 and Yearwood became a bonus mom to his three grown daughters from his first marriage.

The "Friends in Low Places" singer previously admitted that he wasn’t always a great husband.

"I sucked at being a husband, I was horrible at it," he told Billboard of his first marriage to Sandy Maul, which ended with a messy divorce in 2000. "I was
horrible at being a dad. I had to get my s--- together."

Regarding his marriage to Yearwood, he said, "The person you’re with [does make] a huge difference in your life."

The "She’s in Love With the Boy" songstress told E!
</item 6>

<item 7>
Country music couples Tim McGraw, Faith Hill and Garth Brooks, Trisha Yearwood share tips to lasting marriages (FOX News - Entertainment,
2023-11-27T11:00:44+00:00)
The rule that works for them? "It’s always family first."

CLICK HERE TO SIGN UP FOR THE ENTERTAINMENT NEWSLETTER

WATCH: KEITH URBAN TALKS OPENING THE 2023 ACM AWARDS AND HIS MARRIAGE WITH NICOLE KIDMAN

"It's balanced, so it means it goes out of balance sometimes, and we just put it back in balance," Urban told Fox News Digital ahead of the 2023 ACM Awards this
year. "It's never perfectly in balance, but we get it back on track."

Kidman and Urban, both Australian, met in 2005. Kidman had previously been married to actor Tom Cruise, with whom she adopted two children over the course of
their marriage.

The lovebirds are parents to Sunday Rose and Faith Margaret.
</item 7>

<item 8>
A timeline of Will Smith and Jada Pinkett Smith’s relationship amid separation (The Independent - Life and Style, 2023-10-12T18:10:45+00:00)
Here’s a timeline of their relationship.

1994: Will and Jada meet on the set of The Fresh Prince of Bel-Air

Will and Jada met after she auditioned for the role of Will’s girlfriend on The Fresh Prince of Bel-Air. While she did not get the part, the pair hit it off -
despite Will being married to Sheree Zampino at the time, with who he shares son Trey.

“I had a realisation I wasn’t with the person I was supposed to be with,” he told Jada’s Red Table Talk in 2018. “I was sitting in a [bathroom] stall and I was
crying and laughing uncontrollably, and I knew [Jada] was the woman I was supposed to be with.”

Will and Jada in 2000 (Getty)

1995: The pair officially begin dating

It wasn’t until 1995 that Will and Jada began seriously dating after Will finalised his divorce from Zampino.
</item 8>

<item 9>
Will Smith speaks to crowd about ‘tumultuous’ relationship with Jada Pinkett Smith (The Independent - Life and Style, 2023-10-19T16:16:20+00:00)
Prior to sharing the video, Smith showed his support for his partner and her success in a statement toThe New York Times. During the interview, the outlet noted
that Smith said his wife’s memoir “kind of woke him up” and that he has now realised she is more “resilient, clever and compassionate than he’d understood”.

“When you’ve been with someone for more than half of your life, a sort of emotional blindness sets in, and you can all too easily lose your sensitivity to their
hidden nuances and subtle beauties,” he added.

In an interview with People published on 10 October, Jada first revealed that she and her husband were living separately. “We’ve been doing some really
heavy-duty work together,” she said. “We just got deep love for each other and we are going to figure out what that looks like for us.”
</item 9>

<item 10>
A timeline of Will Smith and Jada Pinkett Smith’s relationship amid separation (The Independent - Life and Style, 2023-10-12T18:10:45+00:00)
Stay ahead of the trend in fashion and beyond with our free weekly Lifestyle Edit newsletter Stay ahead of the trend in fashion and beyond with our free weekly
Lifestyle Edit newsletter Please enter a valid email address Please enter a valid email address SIGN UP I would like to be emailed about offers, events and
updates from The Independent. Read our privacy notice Thanks for signing up to the

Lifestyle Edit email {{ #verifyErrors }} {{ message }} {{ /verifyErrors }} {{ ^verifyErrors }} Something went wrong. Please try again later {{ /verifyErrors }}

Jada Pinkett Smith has revealed that she and husband Will Smith have been separated for the last seven years.

The Girls Trip star, 52, shared in a new interview with People published on 11 October that she and the King Richard actor, 55, are “still figuring it out” when
it comes to their marriage of 26 years. She explained at the time of the 2022 Academy Awards, when Will slapped Chris Rock, they had been separated for six
years.
</item 10>

<item 11>
A timeline of Will Smith and Jada Pinkett Smith’s relationship amid separation (The Independent - Life and Style, 2023-10-12T18:10:45+00:00)
1997: Will and Jada get engaged and married

Will popped the question to Jada in November 1997 before getting married just one month later in Baltimore.

Jada wasn’t initially sold on the idea of marriage. She told People in 2019: “I never wanted to get married. But my mother was like: ‘You have to get married’ -
she’s so old-school - and Will wanted a family. So I said: ‘All right, maybe it’s something I should do.’”

1998: Their first child is born

Jada and Will’s first child together, son Jayden, was born in July 1998.

2000: Their second child was born

Jada and Will welcomed daughter Willow in 2000.
</item 11>

<item 12>
Will Smith speaks to crowd about ‘tumultuous’ relationship with Jada Pinkett Smith (The Independent - Life and Style, 2023-10-19T16:16:20+00:00)
His recent comments come after Jada made major revelations about their marriage in her memoir, including how she and Will have been separated for seven years.

During the event in Baltimore, Will began by speaking to the crowd about his love and admiration for his partner, who he married in 1997. “I just really wanted
to come out and just be here and hold it down for you the way you have held it down for me,” he said during the event, as reported by The Baltimore Sun.

The King Richard star went on to describe the challenges and achievements he’s had throughout his marriage, adding: “We have had a very, very long and
tumultuous [relationship]. We call it ‘brutiful.’ It was brutal and beautiful at the same time."

At another point during the event, Will referred to his union with Jada as a “sloppy public experiment in unconditional love,” according to the Baltimore
Banner.
</item 12>

<item 13>
Jada Pinkett Smith reveals why she and Will Smith never signed a prenup (The Independent - Life and Style, 2023-10-16T15:48:10+00:00)
“We love our family and we love each other. It’s more of a life partnership," Jada explained. "Now, 10 years from now, Hoda, who knows?”

During a 2018 episode of her Facebook Watch series, Red Table Talk, Jada doubled down on her stance about divorce, as she recalled the the hard conversation she
had with Will about the topic before they got married.

(Getty Images)

“I told Will from the gate, I said let me tell you something: ‘If you marry me, know this: we’re gonna be together. We’re going to be under the same roof,’” she
said. “For me personally, I’m not mature enough to have a divorce, I’m just not. I don’t think I would ever be mature enough, I don’t.”
</item 13>

<item 14>
Country music couples Tim McGraw, Faith Hill and Garth Brooks, Trisha Yearwood share tips to lasting marriages (FOX News - Entertainment,
2023-11-27T11:00:44+00:00)
The "She’s in Love With the Boy" songstress told E! News on the ACM Awards red carpet that her relationship with Brooks is "always a first date, you know? It
just really is," when asked about their secret for a long-lasting marriage. Brooks and Yearwood have been married for 18 years.

AMY GRANT TALKS 'HEALING JOURNEY' AFTER HEAD INJURY FROM BIKE ACCIDENT AT KENNEDY CENTER HONORS

Amy Grant and Vince Gill

The Queen of Christian Pop Amy Grant and the Grammy Award-winning country artist Vince Gill have found their way into each other’s hearts with their love for
music.

Grant has been married to country star Gill since 2000. The two have a daughter named Corrina.

Last July, Grant was hospitalized due to a bike accident and suffered a traumatic head injury.
</item 14>

<item 15>
A timeline of Will Smith and Jada Pinkett Smith’s relationship amid separation (The Independent - Life and Style, 2023-10-12T18:10:45+00:00)
“We’ve been doing some really heavy-duty work together,” Jada said. “We just got deep love for each other and we are going to figure out what that looks like
for us.”

The pair have been married since 1997 and share son Jaden, 25, and daughter Willow, 22. The Fresh Prince of Bel-Air star also has a son Trey, 30, whom he shares
with his first wife, Sheree Zampino.

As for her children, Jada praised them for how they’ve helped her grow. “My children, they’re little gurus. They’ve taught me a deep sense of self-acceptance,”
she told the outlet.

Jada and Will have often opened up about their relationship over the years, and have had very public ups and downs throughout their marriage. Here’s a timeline
of their relationship.
</item 15>

<item 16>
Jada Pinkett Smith and Will Smith have been separated since 2016 - when should couples just get divorced? (The Independent - Life and Style,
2023-10-16T13:41:30+00:00)
“I told Will from the gate, I said let me tell you something: ‘If you marry me, know this: we’re gonna be together. We’re going to be under the same roof,’” she
said during a 2018 episode of Red Table Talk. “For me personally, I’m not mature enough to have a divorce, I’m just not. I don’t think I would ever be mature
enough, I don’t.”

Will - who divorced his first wife, Sheree Zampino, in 1994 - has also shared similar sentiments about making his marriage with Jada work. Back in 2006, the
Fresh Prince of Bel-Air star first explained to MTV News that divorce wasn’t an option for him and his second wife. “With Jada, I stood up in front of God and
said: ‘Til death do us part,’” he said at the time. “So there are two possible outcomes.
</item 16>

<item 17>
Jada Pinkett Smith reveals why she and Will Smith never signed a prenup (The Independent - Life and Style, 2023-10-16T15:48:10+00:00)
Jada then praised her children for how they’ve helped her grow, adding: “My children, they’re little gurus. They’ve taught me a deep sense of self-acceptance.”

On 16 October, Will broke his silence on his wife’s comments during an interview with the New York Times. The outlet noted that he said his partner’s memoir
“kind of woke him up” and that he has now realised she is more “resilient, clever and compassionate than he’d understood”.

“When you’ve been with someone for more than half of your life, a sort of emotional blindness sets in, and you can all too easily lose your sensitivity to their
hidden nuances and subtle beauties,” Will added.
</item 17>

<item 18>
Jada Pinkett Smith and Will Smith have been separated since 2016 - when should couples just get divorced? (The Independent - Life and Style,
2023-10-16T13:41:30+00:00)
“I feel as though Will has a tremendous love and commitment to Jada, as well as to the marriage and the family unit,” she said. “The pride that he takes in
defending his wife is extraordinary, almost to the detriment of his image, at times.”

Ultimately, the public will never fully know what “heavy-duty work” Will and Jada are doing in their relationship, and according to Winter, it’s not necessarily
any of our business. Still, she believes that their choice to separate is something fluid and outside of the traditional marriage design - an evolving model
that could also come to serve other couples. If Will and Jada have been spending seven years apart as a married couple, why would they decide to go back to
living in the same household?

“They’re in the rough with a machete, carving a new path for themselves,” Winter said. “Why would they say: ‘Hey, let’s go back to the house and just relax?’
</item 18>

<item 19>
Jada Pinkett Smith and Will Smith have been separated since 2016 - when should couples just get divorced? (The Independent - Life and Style,
2023-10-16T13:41:30+00:00)
Stay ahead of the trend in fashion and beyond with our free weekly Lifestyle Edit newsletter Stay ahead of the trend in fashion and beyond with our free weekly
Lifestyle Edit newsletter Please enter a valid email address Please enter a valid email address SIGN UP I would like to be emailed about offers, events and
updates from The Independent. Read our privacy notice Thanks for signing up to the

Lifestyle Edit email {{ #verifyErrors }} {{ message }} {{ /verifyErrors }} {{ ^verifyErrors }} Something went wrong. Please try again later {{ /verifyErrors }}

Longtime Hollywood couple Will Smith and Jada Pinkett Smith sent shockwaves around the world this week when the Red Table Talk host revealed that she and the
actor have been separated since 2016. Both Jada and Will have previously doubled down on their stance against getting a divorce, but her recent reveal about
their lengthy separation poses a new question: When should couples just get a divorce?
</item 19>

<item 20>
A timeline of Will Smith and Jada Pinkett Smith’s relationship amid separation (The Independent - Life and Style, 2023-10-12T18:10:45+00:00)
he wrote on Facebook at the time. “So, in the interest of redundant, repetitious, over and over-again-ness… Jada and I are… NOT GETTING A DIVORCE!!!!!!!!!!!!!”

2018: Will revealed that he and Jada don’t refer to themselves as married

In an episode of TIDAL’s Rap Radar podcast, Will said he and Jada “refer to ourselves as life partners, where you get into that space where you realise you are
literally with somebody for the rest of your life. There’s no deal breakers. There’s nothing she could do - ever. Nothing that would break our relationship. She
has my support till death and it feels so good to get to that space.”
</item 20>

<item 21>
Will Smith speaks to crowd about ‘tumultuous’ relationship with Jada Pinkett Smith (The Independent - Life and Style, 2023-10-19T16:16:20+00:00)
However, during an appearance on the Today show on 16 October, Jada clarified to Hoda Kotb that she and the Suicide Squad actor are “working hard” and are
“concentrating on healing” to get their relationship to a better place.

“There’s no finding another great love, and I think that’s the point,” she said. “It’s like we are in a place now that we are in a deep, healing space. And we
are really concentrating on healing the relationship between us.”

The Girls Trip star continued: “There’s no divorce on paper. We really have been working hard. That’s the whole thing. We are working very hard at bringing our
relationship together. Back to a life partnership.”
</item 21>

<item 22>
Country music couples Tim McGraw, Faith Hill and Garth Brooks, Trisha Yearwood share tips to lasting marriages (FOX News - Entertainment,
2023-11-27T11:00:44+00:00)
I think you have those things in play, hopefully, you can overcome whatever obstacles."

WATCH: CHRIS STAPLETON ON KEY TO SUCCESSFUL MARRIAGE WITH WIFE OF 16 YEARS

Morgane sings background on 10 of her husband's songs on his album "Higher" and is also a producer on the project. Stapleton’s wife spends every performance
with him on stage with a tambourine in hand.

While Stapleton got his big break in the country scene eight years ago with his album "Traveller," he has previously addressed other challenges he has faced .
He recently revealed he and his wife started going to therapy together.

Morgane has been the country star’s muse for nearly two decades. The two met while working at neighboring music publishing companies on Music Row. Chris and
Morgane tied the knot in October 2007.

The Stapletons share five children , three of them boys under 6.
</item 22>

<item 23>
Jada Pinkett Smith and Will Smith have been separated since 2016 - when should couples just get divorced? (The Independent - Life and Style,
2023-10-16T13:41:30+00:00)
They’re really exploring something vastly different. It doesn’t end up that you go back into that little box of ‘this is a marriage, we’re living together’. It
just doesn’t do that.”

Every relationship is different, living in the public eye or not. Although living separately may not be an issue for some couples, there can still be some major
signs that it’s time to leave a relationship behind. “When there is no stone left unturned, or when they have tried every single combination possible to make
the relationship function and yet it doesn’t, that’s the time to pull the plug,” Winter added. “They’ve done their individual work and they have done the work
together and ended up in the same place.”

Will and Jada’s relationship could end in a variety of ways. The celebrity couple could stay separated, move back in together as a married pair, or they can get
a divorce.
</item 23>

<item 24>
Country music couples Tim McGraw, Faith Hill and Garth Brooks, Trisha Yearwood share tips to lasting marriages (FOX News - Entertainment,
2023-11-27T11:00:44+00:00)
Country music couples have serenaded their way into each other’s hearts for years.

Much like the resilient love story of Tim McGraw and Faith Hill or Garth Brooks and Trisha Yearwood, there's a sweet melody in the lives of several country
music stars who have weathered the storms of fame while creating strong bonds in their lasting romances.

Beyond the stage lights, these loving country music couples – or musicians and their long-lasting partners – have proven they’ve kept in tune with one another
through the highs and lows of their relationships.

TIM MCGRAW CONFESSES MAKING LOVE TO THIS SONG LED TO 27-YEAR MARRIAGE WITH FAITH HILL

Tim McGraw and Faith Hill

Tim McGraw shared a few secrets about his marriage to his wife of nearly 30 years, Faith Hill.



"I don’t know if there’s a key.
</item 24>

<item 25>
Country music couples Tim McGraw, Faith Hill and Garth Brooks, Trisha Yearwood share tips to lasting marriages (FOX News - Entertainment,
2023-11-27T11:00:44+00:00)
The lovebirds are parents to Sunday Rose and Faith Margaret.

CARRIE UNDERWOOD SAYS SHE ‘SWORE’ AS A CHILD SHE WOULD ‘NEVER’ MARRY A HUNTER: ‘NOT IN A MILLION YEARS’

Carrie Underwood and Mike Fisher

Carrie Underwood and Mike Fisher have been going strong for 13 years of marriage.

The "Love Wins" singer and former NHL player previously credited their faith in helping them overcome obstacles in their relationship.

"That's where our faith comes in, I think it gives us a center ground where that's the most important thing in anything," Fisher shared on the "Mike and Carrie:
God & Country" digital series.

"And then, your differences, if they're rooted in that, I know your heart, you know my heart, there's always a way and it always is God working in it."

The two tied the knot in 2010 and share two young sons – Isaiah and Jacob.
</item 25>

<item 26>
A timeline of Will Smith and Jada Pinkett Smith’s relationship amid separation (The Independent - Life and Style, 2023-10-12T18:10:45+00:00)
But the structure of the life that we had established was strangling both of us.”

2022: No infidelity statement and Oscars incident

During an interview on CBS Sunday Morning earlier this month, Will said he and Jada had never accused each other of cheating.

He said: “Never. There’s never been infidelity in our marriage...And we have never surprised one another with anything ever..I have decided that chatter about
my life can be of a benefit to people. I think that chatter is the first stage to having a real conversation and being able to truly explore if some of the
things in your heart are loving, or poisonous.”

In March 2022, Will slapped Chris Rock at the 94th annual Oscars before he yelled at the comedian to “keep my wife’s name out your f***ing mouth”. It quickly
became the most talked-about moment of the evening with the pair initially appearing to laugh off the tense moment.

The altercation came after Rock said: “Jada, I love you.
</item 26>

<item 27>
Jada Pinkett Smith reveals why she and Will Smith never signed a prenup (The Independent - Life and Style, 2023-10-16T15:48:10+00:00)
“Listen, weddings are beautiful, but they can be very romanticised,” Jada said. “I feel that was a very real moment for the two of us to look each other in the
eyes, recognise that there would be tough times in this journey and to say to each other: ‘No matter what, we’re going to figure it out and that’s why we don’t
need a prenup, because I’m making a promise that divorce won’t be necessary, that we will figure this out.’”

The Girls Trip star explained how she and Will casually promised not to get a divorce, and how that decision impacted their perspective on on marriage.

“And we made that promise to each other without all of the bridal wedding beauty; it was just sitting on a log in his mother’s backyard, and going: ‘Hey’ -
having to really look at the possibility of us not being together,” she said.

This isn’t the first time that Jada has opened up about her long-term commitment to her husband.
</item 27>

<item 28>
Jada Pinkett Smith and Will Smith have been separated since 2016 - when should couples just get divorced? (The Independent - Life and Style,
2023-10-16T13:41:30+00:00)
However, there are still certain behaviours in a marriage that could signal it’s time to get a divorce.

“If you feel disrespected by your partner, feel humiliated, or were cheated on, you probably feel ready to split,” Lucas said. “I also think a real big one is,
if you lose sexual attraction for your partner and you’ve actively tried to get it back and can’t, it’s time to go.”
</item 28>

<item 29>
Will Smith speaks to crowd about ‘tumultuous’ relationship with Jada Pinkett Smith (The Independent - Life and Style, 2023-10-19T16:16:20+00:00)
Stay ahead of the trend in fashion and beyond with our free weekly Lifestyle Edit newsletter Stay ahead of the trend in fashion and beyond with our free weekly
Lifestyle Edit newsletter Please enter a valid email address Please enter a valid email address SIGN UP I would like to be emailed about offers, events and
updates from The Independent. Read our privacy notice Thanks for signing up to the

Lifestyle Edit email {{ #verifyErrors }} {{ message }} {{ /verifyErrors }} {{ ^verifyErrors }} Something went wrong. Please try again later {{ /verifyErrors }}

Will Smith has spoken out about his “tumultuous” relationship with his wife, Jada Pinkett Smith, while speaking to a crowd of fans in Baltimore, Maryland.

The 55-year-old actor took the stage at the Enoch Pratt Free Library on 18 October, as he made an appearance at a press event for his wife’s book, Worthy,
alongside their two children – Jaden, 25, and Willow, 22.
</item 29>

<item 30>
Jada Pinkett Smith and Will Smith have been separated since 2016 - when should couples just get divorced? (The Independent - Life and Style,
2023-10-16T13:41:30+00:00)
“So there are two possible outcomes. One, we are going to be together ‘til death, or two, I am dead.”

Speaking to The Independent, Lucas noted that while it’s important for both parties to be invested in their relationships, promising not to get a divorce could
spark feelings of resentment down the line. Fans aren’t fully aware of why Will and Jada made that promise to each other, but the dating coach believes that an
agreement like theirs could create a false narrative about a divorce.

Jada Pinkett Smith y Will Smith (Getty Images)

“Getting divorced shouldn’t feel like a taboo because people grow apart and that’s fine,” he explained. “People get stuck in relationships because of their
friends and family or societal pressure, and they worry about getting divorced. They think a divorce has a stigma to its name, which it doesn’t, and they push
aside the fact that they still essentially feel trapped with someone they don’t want to be with.”
</item 30>

<item 31>
A timeline of Will Smith and Jada Pinkett Smith’s relationship amid separation (The Independent - Life and Style, 2023-10-12T18:10:45+00:00)
Less than two weeks later, Jada and Will appeared on an episode of Jada’s Red Table Talk where Jada confirmed that she did have a relationship with Alsina,
saying that she and Will were separated at the time.

“We decided that we were going to separate for a period of time and you go figure out how to make yourself happy and I’ll figure out how to make myself happy,”
Jada said at the time.

“From there, as time went on, I got into a different kind of entanglement with August... Yes, it was a relationship absolutely.”

Jada also said that Will didn’t give permission, as the only person who could give her permission was herself.

2021: Jada discusses her and Will’s sex life, Will’s memoir is released

In another episode of Red Table Talk in October 2021, Jada said it “takes work” to maintain a spark in the bedroom.

“It’s hard... the thing Will and I talk about a lot is the journey.
</item 31>

<item 32>
A timeline of Will Smith and Jada Pinkett Smith’s relationship amid separation (The Independent - Life and Style, 2023-10-12T18:10:45+00:00)
The altercation came after Rock said: “Jada, I love you. GI Jane 2, can’t wait to see you,” referring to Jada’s shaved head. While accepting the award for Best
Actor, Will became teary as said he was a “fierce defender of his family”.
</item 32>

<item 33>
A timeline of Will Smith and Jada Pinkett Smith’s relationship amid separation (The Independent - Life and Style, 2023-10-12T18:10:45+00:00)
“It’s hard... the thing Will and I talk about a lot is the journey. We started in this [relationship] at a very young age, 22 years old... I think you expect
your partner to know - especially when it comes to sex. It’s like: ‘Well, if you love me, you should know. If you love me, you should read my mind.’ That’s a
huge pitfall,” she said at the time.

The next month, Will’s memoir is released which details several issues the couple have had over the years. He wrote they were “suffering the brutal death of our
romantic fantasies, the burning away of the idealistic illusion of the perfect marriage and the perfect family. Neither of us wanted a divorce; we knew we loved
each other, and some aspects of our union were magical. But the structure of the life that we had established was strangling both of us.”
</item 33>

<item 34>
Jada Pinkett Smith and Will Smith have been separated since 2016 - when should couples just get divorced? (The Independent - Life and Style,
2023-10-16T13:41:30+00:00)
Perhaps one of the reasons why Jada and Will have promised not to get a divorce is because they also agreed not to sign a prenuptial agreement. In an interview
with Parade published on 13 October, Jada explained it was her special connection with Will that encouraged them not to sign a prenup before getting married.

“I feel that was a very real moment for the two of us to look each other in the eyes, recognise that there would be tough times in this journey and to say to
each other: ‘No matter what, we’re going to figure it out and that’s why we don’t need a prenup, because I’m making a promise that divorce won’t be necessary,
that we will figure this out,’” she recalled. “And we made that promise to each other without all of the bridal wedding beauty; it was just sitting on a log in
his mother’s backyard, and going: ‘Hey’ - having to really look at the possibility of us not being together.”
</item 34>

<item 35>
Country music couples Tim McGraw, Faith Hill and Garth Brooks, Trisha Yearwood share tips to lasting marriages (FOX News - Entertainment,
2023-11-27T11:00:44+00:00)
After her recovery, the "El Shaddai" crooner shared the stage with her husband Gill during the Christmas season for several performances. Grant and Gill have
been married for 23 years.

CHRIS STAPLETON EXPLAINS HOW HE AND WIFE KEEP ROMANCE ALIVE, ‘OVERCOME OBSTACLES’ TOGETHER

Chris Stapleton and Morgane Stapleton

Chris Stapleton revealed a few tips about his marriage to his wife of 16 years, Morgane Stapleton.

"The key to a successful marriage, I’d say communication," Stapleton, 45, told Fox News Digital at the 2023 Rock & Roll Hall of Fame induction ceremony.

"We’re always working on that… love and kindness and patience. I think you have those things in play, hopefully, you can overcome whatever obstacles."
</item 35>

<item 36>
Jada Pinkett Smith and Will Smith have been separated since 2016 - when should couples just get divorced? (The Independent - Life and Style,
2023-10-16T13:41:30+00:00)
(AFP via Getty Images)

“They’re not resolving their problems, they’re rescheduling them. So, if you separate from someone, but you live in a separate house and you’re still together,
it seems to me you’re just not letting go of the past because you want to stick to what’s familiar,” he claimed. “People stick to what they know, and it’s like
you have a tether to that person. Your brain’s like: ‘I cannot let go of them because I am scared of the unknown.’ I don’t think I’ve ever seen a couple
separate and come back again.”

It’s unclear whether Jada and Will plan on ending their separation and living in the same home again. However, the couple have been candid about their plans to
not get a divorce. Jada previously recalled that when she first decided to get married to Will in 1997, it would be for the long haul.
</item 36>

<item 37>
Jada Pinkett Smith and Will Smith have been separated since 2016 - when should couples just get divorced? (The Independent - Life and Style,
2023-10-16T13:41:30+00:00)
Although they’ve made their dedication to each other quite clear, there have been some grey areas over the last seven years about the terms of Will and Jada’s
separation. In 2020, Jada made headlines when she revealed in a Red Table Talk episode with her husband that she had a relationship with Alsina. She explained
that she and her husband were “separated amicably” when the romance occurred, which had not been disclosed to the press at the time. “We decided that we were
going to separate for a period of time and you go figure out how to make yourself happy and I’ll figure out how to make myself happy,” Jada said. As the Girls
Trip star recalled that she “got into a different kind of entanglement with August,” she was prompted by Will to confirm it “was a relationship, absolutely.”
</item 37>

<item 38>
Country music couples Tim McGraw, Faith Hill and Garth Brooks, Trisha Yearwood share tips to lasting marriages (FOX News - Entertainment,
2023-11-27T11:00:44+00:00)
"You know, there’s a lot to be said about that. So we’re not in each other’s face all the time. He’s not in the business, so we have different interests, but
yet we have the things we love to do together. So it was meant to be, I think. He was the one I was supposed to have and vice versa."

The sweet couple had been married since 1966. Parton first met Dean when she was 18, and he was 21.

APP USERS CLICK HERE

Like any relationship, they had a few highs and lows, however, the singer-songwriter revealed a good laugh keeps the chemistry alive.

"We both have a warped sense of humor. And I think humor, honestly, is one of the best things when you’re married like that.
</item 38>

<item 39>
Jada Pinkett Smith and Will Smith have been separated since 2016 - when should couples just get divorced? (The Independent - Life and Style,
2023-10-16T13:41:30+00:00)
In an interview with People on 10 October, Jada shared that during the 2022 Academy Awards - when Will slapped Chris Rock after he cracked a joke about Jada’s
appearance - the pair had actually been separated for six years. “We’ve been doing some really heavy-duty work together,” she explained, while promoting her new
memoir, Worthy. “We just got deep love for each other and we are going to figure out what that looks like for us.”

She praised her and Will’s two children - Jaden, 25, and Willow, 22 - for being her “little gurus” throughout this time, noting that they’ve taught her “a deep
sense of self-acceptance”. Although the married couple are not living together, she insisted that their marriage has never been an open one, as she and Will
have “eliminated the chance of betrayal” while going on to live their “separate lives”.
</item 39>

<item 40>
Jada Pinkett Smith and Will Smith have been separated since 2016 - when should couples just get divorced? (The Independent - Life and Style,
2023-10-16T13:41:30+00:00)
This isn’t the first time that Jada and Will have taken some time apart from each other. During a 2020 episode of her Facebook Watch series, Red Table Talk,
Jada disclosed that while she and Will were separated amicably, she had a relationship with singer August Alsina, describing their involvement as an
“entanglement”.

Throughout their marriage of 26 years, the A-listers have made it clear that divorce was never in the cards. Jada furthered that belief during a preview for an
interview with Today’s Hoda Kotb, which aired on 13 October. “I made a promise that there will never be a reason for us to get a divorce,” she said. “We will
work through, whatever. I just haven’t been able to break that promise.”

Of course, outsiders aren’t fully aware of the “heavy-duty work” that Jada and Will have done throughout their marriage.
</item 40>

<item 41>
Britney Spears and Kevin Federline: A complete timeline of their relationship (The Independent - Life and Style, 2023-10-20T15:02:26+00:00)
Stay ahead of the trend in fashion and beyond with our free weekly Lifestyle Edit newsletter Stay ahead of the trend in fashion and beyond with our free weekly
Lifestyle Edit newsletter Please enter a valid email address Please enter a valid email address SIGN UP I would like to be emailed about offers, events and
updates from The Independent. Read our privacy notice Thanks for signing up to the

Lifestyle Edit email {{ #verifyErrors }} {{ message }} {{ /verifyErrors }} {{ ^verifyErrors }} Something went wrong. Please try again later {{ /verifyErrors }}

It may be over a decade since Britney Spears and Kevin Federline ended their marriage, but the former couple continue to have their ups and downs when it comes
to co-parenting their two teenage sons, Sean Preston and Jayden.

Ahead of the release of the pop star’s memoir, The Woman in Me, which is due for release on 24 October, fans are anticipating Spears will share new details
about her relationship with her second husband, Federline.
</item 41>

<item 42>
Country music couples Tim McGraw, Faith Hill and Garth Brooks, Trisha Yearwood share tips to lasting marriages (FOX News - Entertainment,
2023-11-27T11:00:44+00:00)
Even if you have a problem, if you have a great sense of humor, if you say something you can’t take back [you] usually have some crazy way of getting out of
it," Parton remarked.

NICOLE KIDMAN, KEITH URBAN OSCARS PDA HEATS UP RED CARPET

Keith Urban and Nicole Kidman

Keith Urban and Hollywood actress Nicole Kidman have a few rules that keep their union strong.

While the couple have been married for 17 years, Urban gave a glimpse into their long-lasting relationship and shared that it is not always easy managing his
career with his personal life.

The rule that works for them? "It’s always family first."
</item 42>

<item 43>
A timeline of Will Smith and Jada Pinkett Smith’s relationship amid separation (The Independent - Life and Style, 2023-10-12T18:10:45+00:00)
She has my support till death and it feels so good to get to that space.”

2020: August Alsina claims he had an affair with Jada

August Alsina and Jada were introduced in 2015, but it wasn’t until 2020 that he claimed that he and Jada had dated while she was married and that her and
Will’s marriage was open during that time.

Alsina said Will gave him and Jada his “blessing”, adding: “I actually sat down with Will and had a conversation due to the transformation from their marriage
to life partnership that they’ve spoken on several times and it not involving romanticism.”

Alsina added he “totally gave myself to that relationship for years of my life and I truly and really, really deeply loved and have a ton of love for her.”

The same day Alsina’s claims surfaced Jada’s reps said they were “absolutely not true”.
</item 43>

<item 44>
Jada Pinkett Smith reveals why she and Will Smith never signed a prenup (The Independent - Life and Style, 2023-10-16T15:48:10+00:00)
I don’t think I would ever be mature enough, I don’t.”

The Fresh Prince of Bel-Air star has also shared similar sentiments, as he said during an appearance on the Ellen Degeneres Show that “divorce just can’t be an
option” for him and Jada. “It’s really that simple. And I think that’s the problem with LA - there are so many options. So a huge part of the success for [Jada]
and I is that we just removed the other options.”

Last week, Jada made headlines when she revealed that at the time of the 2022 Academy Awards, when Will slapped Chris Rock, she and her husband had been
separated for six years. “We’ve been doing some really heavy-duty work together,” she said during an interview with People. “We just got deep love for each
other and we are going to figure out what that looks like for us.”
</item 44>

<item 45>
Will Smith speaks to crowd about ‘tumultuous’ relationship with Jada Pinkett Smith (The Independent - Life and Style, 2023-10-19T16:16:20+00:00)
Speaking to the crowd, Will said that Jada’s positive relationship with Zampino allowed all three of his children the chance to grow up together.

“Can you show up and love somebody for the rest of your life, even when you don’t agree with them?” he asked. “Jada is the best friend I have ever had on this
planet and I am going to show up for her and support her for the rest of my life.”

This isn’t the first time that Will has opened up about his relationship, as it’s continued to make headlines. Earlier this week, he appeared to mock the
publicity storm surrounding him and Jada in a video titled “Official statement” shared on Instagram. “So, here’s the thing. My opinion is... uh…” the actor
said, before sneezing into the crook of his arm. As he sneezed, the video comically zoomed out to show several different landscapes including lakes and
mountains.
</item 45>

<item 46>
A timeline of Will Smith and Jada Pinkett Smith’s relationship amid separation (The Independent - Life and Style, 2023-10-12T18:10:45+00:00)
Will and Jada with their son Jayden in 2003 (Getty)

2013: Jada denies open marriage rumours (sort of)

After a quiet decade and a half making movies and raising their children, Jada took to Facebook to address rumours she and Will were in an open relationship.

She wrote: “Here is how I will change my statement... Will and I BOTH can do WHATEVER we want, because we TRUST each other to do so. This does NOT mean we have
an open relationship... this means we have a GROWN one.”

2015: Will addresses divorce rumours

Will addresses persistent separation rumours by clarifying the pair were not getting a divorce.

“Under normal circumstances, I don’t usually respond to foolishness. But, so many people have extended [to] me their ‘deepest condolences’ that I figured -
‘What the hell… I can be foolish, too!’” he wrote on Facebook at the time.
</item 46>

<item 47>
Will Smith speaks to crowd about ‘tumultuous’ relationship with Jada Pinkett Smith (The Independent - Life and Style, 2023-10-19T16:16:20+00:00)
He went on to explain that he’s “happier than [he’s] ever been in [his] entire life” and praised Jada for continuing to be by his side.

“I have achieved every single thing I have ever wanted in my entire life. There is not one thing left that I desire in this world - all of the awards, all of
the money, the family - everything I’ve ever dreamed,” he said. “And those dreams were largely built on the foundation of Jada’s sacrifices. There were many
times when Jada put her career aside so I could follow the dreams of mine.”

The Fresh Prince of Bel-Air star thanked his wife for putting him “before herself” and for maintaining a good relationship with his ex-wife Sheree Zampino. Will
and Zampino share a 30-year-old son, Trey Smith, who was also present for the book event at the Enoch Pratt Free Library.
</item 47>

<item 48>
Country music couples Tim McGraw, Faith Hill and Garth Brooks, Trisha Yearwood share tips to lasting marriages (FOX News - Entertainment,
2023-11-27T11:00:44+00:00)
"I don’t know if there’s a key. We always say we’re 27 years coming up, it’s like 96 in show business," he quipped during an interview with "Entertainment
Tonight Canada." "It’s almost like dog years."

Although the country star humbly admitted he doesn’t have the "key" to a successful marriage, he sure knows the way to his wife’s heart after celebrating over
two decades together.

To make their marriage work, McGraw confessed he made a certain promise to Hill at the start of their relationship.

"We just made a commitment early on, when we first decided we were getting married and having kids, that we wouldn’t just walk out the door when problems
arose," he explained.

McGraw and Hill, both 56, met in 1994 but didn't start dating until 1996. They got married later that year. The couple share three daughters: Gracie, 26;
Maggie, 25; and Audrey, 21.
</item 48>

<item 49>
Jada Pinkett Smith and Will Smith have been separated since 2016 - when should couples just get divorced? (The Independent - Life and Style,
2023-10-16T13:41:30+00:00)
But the amount of time they’ve spent separated begs questions about all long-term relationships in general. When is it the time for couples to throw the towel
in? And when should separations ultimately become the end result that couples have tried to avoid: divorce.

While there’s never a simple answer to the question, relationship experts have discovered the signs that it’s time to keep fighting for the one you love, or
time to let them go.

Speaking to The Independent, New York City-based relationship expert Susan Winter highlighted the jarring differences between a separation and divorce. When it
comes to divorce, Hollywood couples can notably get involved in lengthy legal processes, from dividing financial assets to creating child custody agreements.
Although we don’t know the terms of Jada and Will’s separation, Winter believes that they’re showcasing a non-conventional relationship that’s not familiar to
the public. Will and Jada’s dynamic includes living in separate homes, but it could be a choice that’s for the better.
</item 49>

<item 50>
Jada Pinkett Smith reveals why she and Will Smith never signed a prenup (The Independent - Life and Style, 2023-10-16T15:48:10+00:00)
Stay ahead of the trend in fashion and beyond with our free weekly Lifestyle Edit newsletter Stay ahead of the trend in fashion and beyond with our free weekly
Lifestyle Edit newsletter Please enter a valid email address Please enter a valid email address SIGN UP I would like to be emailed about offers, events and
updates from The Independent. Read our privacy notice Thanks for signing up to the

Lifestyle Edit email {{ #verifyErrors }} {{ message }} {{ /verifyErrors }} {{ ^verifyErrors }} Something went wrong. Please try again later {{ /verifyErrors }}

Jada Pinkett Smith has revealed why she and her husband Will Smith never signed a prenuptial agreement before getting married.

The former talk show host, 52, spoke candidly about her husband during a recent interview with Parade. While discussing her new memoir, Worthy, Jada revealed
that she and Will didn’t sign a prenup when they were married in 1997 because they knew divorce wasn’t in the cards for them.
</item 50>
=== END ITEM id=329b9e5ab49177c8 ===
