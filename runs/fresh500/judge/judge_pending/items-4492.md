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

This file has 3 items.

=== ITEM id=72a01de4aec3299f ===
Gold sentences and facts:
Sentence 0: Before his fall, Bankman-Fried made himself out to be the Good Boy of crypto — the trustworthy face of a sometimes-shady industry.
  Fact 0.0: Before his fall, Bankman-Fried made himself out to be the Good Boy of crypto
  Fact 0.1: Bankman-Fried was the trustworthy face of a sometimes-shady industry
Sentence 1: Bankman-Fried was even compared to Warren Buffet and many called him the white horse of crypto (TechCrunch never did, for what it’s worth).
  Fact 1.0: Bankman-Fried was even compared to Warren Buffet
  Fact 1.1: Bankman-Fried was called the white horse of crypto by many
  Fact 1.2: TechCrunch never called Bankman-Fried the white horse of crypto
Sentence 2: During cross-examination, Huang said Paradigm pressed Bankman-Fried on the board issue and was told he didn't want investors as directors but he did plan on having a board with experts.
  Fact 2.0: During cross-examination, Huang said Paradigm pressed Bankman-Fried on the board issue
  Fact 2.1: Huang said Bankman-Fried was told that he didn't want investors as directors
  Fact 2.2: Huang said Bankman-Fried did plan on having a board with experts
Sentence 3: The prosecution painted Bankman-Fried as someone who knowingly committed fraud to achieve great wealth, power and influence, while the defense countered that the FTX founder acted in good faith, never meant to commit fraud or steal and basically got in over his head.
  Fact 3.0: The prosecution painted Bankman-Fried as someone who knowingly committed fraud to achieve great wealth, power and influence
  Fact 3.1: The defense countered that the FTX founder acted in good faith
  Fact 3.2: The defense countered that the FTX founder never meant to commit fraud or steal
  Fact 3.3: The defense countered that the FTX founder basically got in over his head

Retrieved items:
<item 1>
How is it still getting worse for Sam Bankman-Fried? (The Verge, 2023-10-12T23:08:14+00:00)
I have been waiting for a juicy cross-examination, as I live for chaos and drama. I am beginning to think I am not going to get one.

Ellison had given, in her direct testimony, fairly damning evidence tying FTX CEO Sam Bankman-Fried to the conspiracy to take FTX customer funds. There were
fake balance sheets, one of which was sent to crypto lender Genesis. After a Genesis representative received the balance sheet, he texted Ellison to tell her
he’d spoken to Bankman-Fried — strongly suggesting that Bankman-Fried was aware of the contents of the fake balance sheet. Not great!

Sam Bankman-Fried, the founder of failed cryptocurrency exchange FTX, is on trial for seven counts of wire fraud and conspiracy. FTX was a fraud “from the
start,” the Securities and Exchange Commission alleges — with a “multi-billion-dollar deficiency caused by his own misappropriation of customer funds.” Follow
along for all the latest news and regular updates from the trial.
</item 1>

<item 2>
The FTX trial is bigger than Sam Bankman-Fried (The Verge, 2023-09-28T12:00:00+00:00)
Bankman-Fried is accused of using “billions of dollars in misappropriated FTX customer deposits” to help buy more than $200 million of real estate for himself,
make billions of dollars of investments for his own interest, and repay Alameda’s lenders, according to the indictment, Additionally, Bankman-Fried allegedly
used more than $100 million of customer funds to make political contributions; prosecutors can show evidence of those contributions in this trial, even though
they aren’t part of the charges brought. A second trial is scheduled for March 2024, with additional charges.

Before his fall, Bankman-Fried made himself out to be the Good Boy of crypto — the trustworthy face of a sometimes-shady industry. He was also very interested
in publicity, sitting for many interviews both before and after the fall of FTX. The quick rise of FTX as an industry force was at least in part due to
Bankman-Fried’s appetite for attention.
</item 2>

<item 3>
Is Sam Bankman-Fried a bad ‘man’ or a good ‘boy’? Lawyers swap opening statements before first witnesses take the stand (Fortune, 2023-10-04T23:32:53+00:00)
Alameda Research, a crypto hedge fund he also owned, argued Rehn. Using Caroline Ellison, his on-again off-again girlfriend and the CEO of Alameda, as a front,
Bankman-Fried had “secret access” to customer money—both cash and crypto—the government claimed.

Moreover, Bankman-Fried allegedly directed employees to conceal the flow of money into FTX’s coffers and forged financial documents distributed to lenders and
investors. “The defendant lied to the world,” Rehn alleged.

And who was this defendant? Not a crypto “boy” genius, as so many in the media (Fortune included) have written, but a “man” who “stole billions of dollars from
thousands of victims,” Rehn said. “You will see the full picture.”

…or a well-meaning founder?
</item 3>

<item 4>
The FTX trial is bigger than Sam Bankman-Fried (The Verge, 2023-09-28T12:00:00+00:00)
If it seems like his peer group supported him, or worse, fawned over him, that’s a real problem for the industry’s reputation.”

After FTX declared bankruptcy, Bankman-Fried went on an extensive media tour, doing interviews with The New York Times’ Andrew Ross Sorkin and Good Morning
America. Even under house arrest, he did interviews, including with The New Yorker. Bankman-Fried seemed to think that if he just explained things, everyone
would understand that what he did was a mistake, not a crime.
</item 4>

<item 5>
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
</item 5>

<item 6>
SBF, riding high on FTX, reportedly offered $5B to Trump to cancel President re-run (TechCrunch, 2023-10-02T13:11:07+00:00)
Come Tuesday, our eyes will be trained on the Manhattan Federal Court for the trial of Sam Bankman-Fried, the disgraced cryptocurrency entrepreneur accused of
orchestrating “one of the biggest financial frauds in American history”: the multibillion-dollar collapse of FTX, the crypto exchange he founded and led.

SBF, as he’s known, has pleaded not-guilty to some seven charges of fraud and conspiracy. But, as we wait to hear both his version and the government’s version
of what happened, there will be another tale recounting how things played out: “Going Infinite,” a book by Michael Lewis chronicling the rise and fall of SBF,
is set to debut on the first day of the trial.

The episode has fired up a lot of people, indignant at what they feel was too-easy treatment for someone who many believe brought down the whole crypto house.

60 Minutes got rightly community noted here.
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
The FTX trial is bigger than Sam Bankman-Fried (The Verge, 2023-09-28T12:00:00+00:00)
That may be risky, but we already know that Bankman-Fried loves risk.

“Is he going to throw the entire industry under the bus?” Wong asks. “An idea like, ‘Everyone was doing this, it’s not fair I’m the only one who was charged?’”
That may not fly in a court of law, but it could absolutely damage public perception of crypto at large.

For instance, just before he was arrested, Bankman-Fried brought forward messages from a crypto group chat in testimony he planned to give before Congress. In
that testimony, he primarily blames Binance and his lawyers at the firm Sullivan & Cromwell.

It’s possible other messages from group chats may be brought into evidence during the trial. That can potentially be embarrassing for the whole industry, Wong
says.

“You can imagine some of these founders, CEOs, people of that echelon talk to each other somewhat informally about what’s going on,” she says.
</item 8>

<item 9>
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
=== END ITEM id=72a01de4aec3299f ===

=== ITEM id=d81ebc21f0bb8b51 ===
Gold sentences and facts:
Sentence 0: Instead it’s Shai Hope, who is happily playing the anchor role, who faces five of the six deliveries.
  Fact 0.0: Shai Hope is happily playing the anchor role.
  Fact 0.1: Shai Hope faces five of the six deliveries.
Sentence 1: 6d ago 22.54 GMT 16th over: West Indies 112-4 (Hope 29, Powell 8) Hope, who is playing an exemplary innings, opens the face to steer Rehan for his first boundary.
  Fact 1.0: A commentary entry was posted 6 days ago at 22:54 GMT.
  Fact 1.1: The entry is for the 16th over.
  Fact 1.2: West Indies were 112-4 in the 16th over.
  Fact 1.3: Hope had 29 and Powell had 8 at that point.
  Fact 1.4: Hope is playing an exemplary innings.
  Fact 1.5: Hope opens the face to steer Rehan for his first boundary.
Sentence 2: 13 Dec 2023 00.58 GMT 12th over: West Indies 102-4 (Hope 26, Hetmyer 1) Just a single and the wicket off the over, Shai Hope can’t break the legspin shackles.
  Fact 2.0: A commentary entry is dated 13 Dec 2023 at 00:58 GMT.
  Fact 2.1: The entry is for the 12th over.
  Fact 2.2: West Indies were 102-4 in the 12th over.
  Fact 2.3: Hope had 26 and Hetmyer had 1 at that point.
  Fact 2.4: The over had just a single and the wicket.
  Fact 2.5: Shai Hope cannot break the legspin shackles.

Retrieved items:
<item 1>
West Indies v England: first T20 international – live (The Guardian, 2023-12-12T21:49:56+00:00)
13 Dec 2023 00.03 GMT 2nd over: West Indies 30-0 (King 21, Mayers 9) Will Jacks to bowl his workmanlike spin at the other end. Uh-Oh! He drops short and Kyle
Mayers murders it, the ball lands on the roof of the stadium. That deserved everything it got. Mayers cuts for three behind point and then King skips jauntily
out of his crease to skim the ball for four down the ground!



12 Dec 2023 23.59 GMT 1st over: West Indies 16-0 (King 16, Mayers) Brandon King gets the home side off to a blistering start, sending Sam Curran down the ground
for four and swiping a brace of SIXES over mid-wicket. Game on!



12 Dec 2023 23.56 GMT No sooner have I sploshed some water on me teabag… the players emerge. West Indies need 172 to win!
</item 1>

<item 2>
West Indies v England: fifth and deciding men’s T20 cricket international – live (The Guardian, 2023-12-21T19:39:01+00:00)
Updated at 23.20 GMT

6d ago 23.16 GMT I suppose it’s appropriate that it ended with a six, the 120th of the series. Hope played a gem of an innings there, calmly anchoring West
Indies in an increasingly nervous chase with a run-a-ball 43. England fought admirably to defend a below-par total; but for Hope, they would probably have done
it.

Updated at 23.17 GMT

6d ago 23.14 GMT WEST INDIES WIN THE SERIES 3-2! 19.2 overs: West Indies 133-6 (Hope 43, Holder 4) That’s it! Hope pings Woakes over extra cover for six to seal
another series victory for West Indies! West Indies’ Shai Hope (right) celebrates with Jason Holder after hitting a six to win the match by 4 wickets.
</item 2>

<item 3>
West Indies v England: first T20 international – live (The Guardian, 2023-12-12T21:49:56+00:00)
13 Dec 2023 01.51 GMT 15th over: West Indies 125-6 (Powell 12, Russell 2) Andre Russell the man to face the hattrick ball… Boo! A decent ball on the stumps is
patted back by the big man. Drama in Barbados, Russell works for a couple. Ahmed takes his cap with a broad smile on his face – he hasn’t had it all his own way
but finishes with 3-39 from his set of four. Advantage England? 47 needed from 30 balls.

Updated at 01.54 GMT

13 Dec 2023 01.47 GMT WICKET! Shepherd c Curran b Rehan Ahmed 0 (West Indies 123-6) Rehan Ahmed on a hattrick! Buttler brings Curran into slip and Shepherd
pokes a leggie to him off his very first ball. Great stuff from Rehan who has turned the game England’s way in the space of a minute.
</item 3>

<item 4>
West Indies v England: first T20 international – live (The Guardian, 2023-12-12T21:49:56+00:00)
12.4 overs: West Indies 108-4 (Hope 27, Powell 6)

Updated at 01.09 GMT

13 Dec 2023 00.58 GMT 12th over: West Indies 102-4 (Hope 26, Hetmyer 1) Just a single and the wicket off the over, Shai Hope can’t break the legspin shackles.
Windies skipper Rovman Powell is the new man and Buttler cranks the pressure by inserting a slip.

Updated at 01.04 GMT

13 Dec 2023 00.52 GMT WICKET! Hetmyer c Duckett b Rashid 1 (West Indies 101-4) Adil Rashid takes his 100th T20I wicket! A crucial one in the context of the game
too – the dangerous Hetmyer is sent on his way for just a single as England look to ramp up the pressure heading into the nub end of this match.
</item 4>

<item 5>
West Indies v England: fifth and deciding men’s T20 cricket international – live (The Guardian, 2023-12-21T19:39:01+00:00)
Photograph: Randy Brooks/AFP/Getty Images King traipses off the pitch. Photograph: Randy Brooks/AFP/Getty Images

Updated at 22.14 GMT

6d ago 21.54 GMT 2nd over: West Indies 20-0 (King 3, Charles 13) Johnson Charles was playher of the match when West Indies beat England at the T20 World Cup 11
years ago. Charles walloped 84 off 56 balls that day, and he looks like he fancies something similar here. He pulls Woakes for a big six, albeit with a hint of
top-edge, and glides a boundary past short third man. West Indies are off to a flyer.
</item 5>

<item 6>
West Indies v England: fifth and deciding men’s T20 cricket international – live (The Guardian, 2023-12-21T19:39:01+00:00)
6d ago 22.05 GMT 4th over: West Indies 34-2 (Charles 15, Hope 1) England needed early wickets to have a realistic chance of victory. One more in the Powerplay,
before they bring on Adil Rashid, would put them right back in the game.



6d ago 22.03 GMT WICKET! West Indies 33-2 (Pooran b Woakes 10) UltraEdge shows Pooran did edge that ball from Topley – but it doesn’t matter because Woakes has
got him! Pooran tried to ride the bounce of an awkward delivery that cramped him for room, took the inside of an angled bat and ricocheted onto the stumps.
Nicholas Pooran looks glum as his bails go flying.
</item 6>

<item 7>
West Indies v England: fifth and deciding men’s T20 cricket international – live (The Guardian, 2023-12-21T19:39:01+00:00)
That is all.”



6d ago 22.13 GMT 6th over: West Indies 39-2 (Charles 16, Hope 5) Charles mistimes a short ball from Woakes just short of Moeen in the covers. In the end Moeen
does well to save the boundary. This has been a good fightback by England, with only nine runs scored in the last three overs.



6d ago 22.09 GMT 5th over: West Indies 37-2 (Charles 15, Hope 4) Topley continues, which makes sense because the spinners will be doing most of the work after
the Powerplay, and concedes only three runs. He has quietly had a good series and is comfortably the most economical seamer on either side.
</item 7>

<item 8>
West Indies v England: fifth and deciding men’s T20 cricket international – live (The Guardian, 2023-12-21T19:39:01+00:00)
6d ago 22.37 GMT 12th over: West Indies 80-3 (Hope 15, Rutherford 20) England appeal unsuccessfully for caught behind when Rutherford misses a swipe at Rashid.
There’s only one review left and they decide not to risk it. A good job too; there was nothing on UltraEdge. Out of nothing Rutherford launches a full ball from
Rashid down the ground for six, almost knocking himself off his feet in the process. West Indies are managing an awkward chase pretty well.
</item 8>

<item 9>
West Indies v England: first T20 international – live (The Guardian, 2023-12-12T21:49:56+00:00)
13 Dec 2023 01.45 GMT WICKET! Shai Hope c Brook b Rehan Ahmed 36 (West Indies 123-5) Ahmed is bunted for SIX by Shai Hope but strikes with the next ball as Hope
holes out!



13 Dec 2023 01.44 GMT 14th over: West Indies 112-4 (Hope 27, Powell 10) Liam Livingstone instead of Rashid and he does well to keep it to singles, England
trying to take this as deep as possible and hope West Indies fluff their lines at the death. West Indies need 55 from 36 balls.
</item 9>

<item 10>
West Indies v England: fifth and deciding men’s T20 cricket international – live (The Guardian, 2023-12-21T19:39:01+00:00)
Photograph: Ricardo Mazalán/AP 𝗔 𝗦𝗜𝗫 𝗧𝗢 𝗙𝗜𝗡𝗜𝗦𝗛! 🙌@WindiesCricket claim the series 3-2 and a white-ball clean-sweep 🏏#WIvENG pic.twitter.com/chrYkHbtcp — Cricket
on TNT Sports (@cricketontnt) December 21, 2023

Updated at 23.34 GMT

6d ago 23.13 GMT 19.1 overs: West Indies 127-6 (Hope 37, Holder 4) Holder inside edges Woakes this far wide of leg stump for three runs. It would have been four
but for an outstanding stop from Rehan Ahmed.
</item 10>

<item 11>
West Indies v England: fifth and deciding men’s T20 cricket international – live (The Guardian, 2023-12-21T19:39:01+00:00)
6d ago 22.33 GMT 11th over: West Indies 71-3 (Hope 14, Rutherford 12) After 23 balls without a West Indian boundary, Rutherford lifts Moeen handsomely over
extra cover for four. That’s an excellent shot which keeps West Indies in control of the run-chase.

Updated at 22.33 GMT

6d ago 22.28 GMT 10th over: West Indies 62-3 (Hope 12, Rutherford 5) West Indies know how dangerous Rashid is and are content to sit on him. I think that was
Charles’ plan as well, but then he saw a low full toss and his brain went rogue. Time for drinks, after which West Indies need 71 from 60 balls.



6d ago 22.25 GMT Rutherford is not out! I need someone else’s glasses: it was comfortably missing leg stump and England have lost a review.
</item 11>

<item 12>
West Indies clinch T20 series after Shai Hope edges hosts past England total (The Guardian, 2023-12-21T23:45:58+00:00)
Amid the wider theme of transformation Adil Rashid’s excellence remains constant. The 35-year-old, who rose to the top of the T20 bowling rankings for the first
time on Wednesday, took two wickets and conceded just 21 while Topley was even better, also claiming a pair of victims but conceding only 17. England take
plenty of positives from this series, but the result was not one.
</item 12>

<item 13>
West Indies v England: first T20 international – live (The Guardian, 2023-12-12T21:49:56+00:00)
13 Dec 2023 00.16 GMT 4th over: West Indies 47-1 (Mayers 18, Hope 5) Tymal Mills comes onto bowl for England for the first time in eighteen months, he has
plenty of T20 skills up his sleeve, can he showcase them here? Hmmm, a couple of wides slanted down the leg side isn’t the best of starts. Mills lets out a
hearty groan at the second. Two full balls are worked for singles… Kablammo! Mills to Mayers – short ball – pulled onto the roof for SIX! What a shot, new ball
please! DROP! And it is Ben Duckett who shells it! It would have been even better than the first grab but the ball smashes into his palm as he leaps to his
right and comes straight out. They stick or they don’t. It’s all happening.
</item 13>

<item 14>
West Indies v England: fifth and deciding men’s T20 cricket international – live (The Guardian, 2023-12-21T19:39:01+00:00)
6d ago 21.39 GMT The difference two days make Tuesday, Tarouba England 267-3, 19 sixes

Thursday, Taroura England 132 all out, five sixes

Updated at 21.45 GMT

6d ago 21.36 GMT WICKET! England 132 all out (Curran c Rutherford b Holder 12) Sam Curran clouts the next ball to long-off to end an increasingly miserable
England innings. They were 109 for four after 14 overs, and then the house fell down. West Indies need 133 to win the series.

Updated at 21.38 GMT

6d ago 21.33 GMT WICKET! England 132-9 (Rashid run out 1) Adil Rashid sacrifices himself, just like in the 2019 World Cup final, so that Curran can stay on
strike. Four balls remaining.
</item 14>

<item 15>
West Indies v England: first T20 international – live (The Guardian, 2023-12-12T21:49:56+00:00)
Russell at his best adds so much to West Indies's side. With him at 7, and Holder, Shepherd and Hosein to follow, West Indies bat incredibly deep — Tim Wigmore
(@timwig) December 12, 2023

Updated at 23.48 GMT

12 Dec 2023 23.46 GMT England all out 171! Tymal Mills gets a gossamer thin edge through to Pooran and England are all out with three deliveries to spare! What
a turnaround for West Indies who were staring down the barrel with England flying 77-0 after six overs.



12 Dec 2023 23.44 GMT WICKET! Rashid b Joseph 0 (England 170-9) Rashid goes to swipe Joseph in the final over and hacks the ball onto his timbers. England nine
down…
</item 15>

<item 16>
West Indies v England: fifth and deciding men’s T20 cricket international – live (The Guardian, 2023-12-21T19:39:01+00:00)
West Indies are off to a flyer.



6d ago 21.49 GMT 1st over: West Indies 7-0 (King 1, Charles 2) There’s some early inswing to the right-handers for Reece Topley. Brandon King survives an LBW
appeal first ball – it was missing leg – before another inswinger to Johnson Charles runs away for four leg-byes. Every boundary hurts when the target is so
low, even in the first over.



6d ago 21.45 GMT After a very short break, the players are back on the field.
</item 16>

<item 17>
West Indies v England: fifth and deciding men’s T20 cricket international – live (The Guardian, 2023-12-21T19:39:01+00:00)
It would have been four but for an outstanding stop from Rehan Ahmed.



6d ago 23.12 GMT 19th over; West Indies 124-6 (Hope 37, Holder 1) Holder is almost run out first ball! He took a very dodgy single to mid-off and was well short
of the crease when Curran just failed to gather Rashid’s throw. Nine to win from six balls, Chris Woakes to bowl them.



6d ago 23.10 GMT WICKET! West Indies 123-6 (Russell c Livingstone b Curran 3) Oh my. Russell slugs a low full toss straight down the throat of Livingstone at
long-on, and England – who have been behind the game throughout this innings – are again dreaming of an improbable victory. West Indies need 10 from 7 balls.
</item 17>

<item 18>
West Indies v England: fifth and deciding men’s T20 cricket international – live (The Guardian, 2023-12-21T19:39:01+00:00)
Adil Rashid (right) celebrates the dismissal of Johnson Charles (left). Photograph: Randy Brooks/AFP/Getty Images

Updated at 22.43 GMT

6d ago 22.17 GMT 7th over: West Indies 51-2 (Charles 26, Hope 7) Rehan Ahmed’s first over disappears for 12. It started quite gently, with four singles and a
two off the first five balls, but then Charles clattered a no-nonsense straight six. “We’re not going to win this, Rob,” writes Guy Hornsby. “But I’m just here
to say I’m still watching for Woakes’ seam position and Rehan’s googly. That is all.”
</item 18>

<item 19>
West Indies clinch T20 series after Shai Hope edges hosts past England total (The Guardian, 2023-12-21T23:45:58+00:00)
after newsletter promotion

Quick Guide How do I sign up for sport breaking news alerts? Show Download the Guardian app from the iOS App Store on iPhone or the Google Play store on Android
by searching for 'The Guardian'.

If you already have the Guardian app, make sure you’re on the most recent version.

In the Guardian app, tap the Menu button at the bottom right, then go to Settings (the gear icon), then Notifications.

Turn on sport notifications. Was this helpful? Thank you for your feedback.

Halfway through their innings they were 62 for three, and if England had 15 more runs at the same point they had also made a complete hash of the rest of it.
That was a trap which, thanks to Hope’s 43-ball 43 as he again steered his side to their target, West Indies avoided. This batting display may have lacked their
usual flamboyance but until the final ball it was entirely appropriate for the occasion.

Amid the wider theme of transformation Adil Rashid’s excellence remains constant.
</item 19>

<item 20>
West Indies v England: fifth and deciding men’s T20 cricket international – live (The Guardian, 2023-12-21T19:39:01+00:00)
6d ago 22.57 GMT WICKET! West Indies 113-5 (Powell c Rashid b Topley 8) England haven’t given this up. Powell edges Topley to short third man, where Rashid
takes a smart low catch to his left. West Indies need 20 from 21 balls. Reece Topley (right) celebrates the dismissal of Rovman Powell. Photograph: Randy
Brooks/AFP/Getty Images

Updated at 23.07 GMT

6d ago 22.54 GMT 16th over: West Indies 112-4 (Hope 29, Powell 8) Hope, who is playing an exemplary innings, opens the face to steer Rehan for his first
boundary. Rehan has struggled as the series has progressed, an d later in the over Powell muscles him over long-on for six. West Indies are 21 runs away from a
hat-trick of T20 series wins this year: South Africa away, India and England at home.
</item 20>

<item 21>
West Indies beat England by four wickets in the first T20I, reaching their target with 11 balls to spare. England surged to 112-2 after ten overs but collapsed,
adding just 59 and losing eight wickets to finish on 171. West Indies hit 14 sixes to England’s six; captain Rovman Powell and Andre Russell powered the chase,
with Powell’s late sixes putting the hosts firmly in control.
</item 21>

<item 22>
West Indies v England: first T20 international – live (The Guardian, 2023-12-12T21:49:56+00:00)
13 Dec 2023 00.20 GMT 5th over: West Indies 56-1 (Mayers 20, Hope 12) Woakes continues, after five balls he’s gone for just three runs. Can he get out of the
over cheaply? No – A length ball is clubbed down the ground for SIX with a minimum of fuss by Shai Hope. West Indies have come out of the traps as well as
England did, one over of the Powerplay left.
</item 22>

<item 23>
West Indies clinch T20 series after Shai Hope edges hosts past England total (The Guardian, 2023-12-21T23:45:58+00:00)
That made it 70 for four and the game was one ball into its ninth over, at which point Liam Livingstone and Moeen Ali had to focus for a while on disaster
prevention rather than entertainment.

Gudakesh Motie is embraced his his West Indies teammates after dismissing England’s in-form Phil Salt. Photograph: Randy Brooks/AFP/Getty Images

Suddenly bowlers were energised by the prospect of posting, for a change, less-than-humiliating figures. Akeal Hosein’s were outstanding, his four overs going
for just 20 and bringing the wickets of Will Jacks and Moeen, undone by a relay catch on the boundary after combining with Livingstone to add 40 for the fifth
wicket. Livingstone followed precisely two overs later, prodding the ball limply back into the hands of Motie, at which point things really fell apart, the last
five wickets surrendered in 20 balls for just 11 runs.
</item 23>

<item 24>
West Indies v England: first T20 international – live (The Guardian, 2023-12-12T21:49:56+00:00)
12 Dec 2023 23.48 GMT An innings of two halves for England From 77 for no loss to 171 all out with three balls to spare. England's recent white ball approach is
a variable one yielding mixed...often frustrating results #WIvENG — Aatif Nawaz (@AatifNawaz) December 12, 2023



12 Dec 2023 23.47 GMT Time to stick the kettle on and raid the fridge before West Indies start their chase. 3-19 for Andre Russell on his comeback for West
Indies, balancing the attack perfectly.
</item 24>

<item 25>
West Indies v England: fifth and deciding men’s T20 cricket international – live (The Guardian, 2023-12-21T19:39:01+00:00)
6d ago 23.36 GMT Jos Buttler’s reaction We probably didn’t adapt quickly enough with the bat – I thought 16o w0uld have been a decent score on a used wicket. It
was a fantastic bowling effort; we did well to hang in the game as long as we did. Phil Salt has had a brilliant series. We found out lots about ourselves as a
team. [On the stop-clock experiment] It was only in the last game that we really noticed it. It’s good to keep the game moving.



6d ago 23.19 GMT England’s miserable white-ball year ends with another series defeat. Plenty of good has come from this series, though, most notably the
performance of Phil Salt. While there are a few slots to fill, most notably at No3, they are in reasonable shape ahead of nexr year’s World Cup.
</item 25>

<item 26>
West Indies v England: first T20 international – live (The Guardian, 2023-12-12T21:49:56+00:00)
13 Dec 2023 01.41 GMT 13th over: West Indies 112-4 (Hope 27, Powell 10) Rehan has two balls left to complete his over. The first ball is flayed for four by
Powell behind point! Valuable runs for West Indies. Rehan’s final ball is a dot, defended by Powell into the off side. West Indies need 60 from 42 balls.

Updated at 01.42 GMT

13 Dec 2023 01.30 GMT Simon Burnton is our man in Barbados and he sends good news! “It’s a 9.35pm restart. We haven’t lost any overs.” We should be underway in
about eight minutes. I believe that 10.10pm local time is the cut off for the match – that’ll be 2.10am here in London town. Excuse me whilst I head to the
kitchen to microdose some Kenco.
</item 26>

<item 27>
West Indies v England: first T20 international – live (The Guardian, 2023-12-12T21:49:56+00:00)
Brutal elegance. Rehan comes back well with two sharply turning leggies. Bosh! Shai Hope gets in on the act and smears a length ball over mid on for the third
six of the over. It’s a learning curve for the tyro spinner but that doesn’t make it any less bruising.



13 Dec 2023 00.23 GMT 6th over: West Indies 59-1 (Mayers 22, Hope 13) Curran is called back, Mills granted just the one over for the time being. Two slower
balls bring two soothing dots for England. A single each to Mayers and Hope. Curran does very well to get out of the over with just three runs conceded.
Powerplay complete. How long till we see some spin from Rehan? Not long at all, he’s on for the next over.
</item 27>

<item 28>
West Indies clinch T20 series after Shai Hope edges hosts past England total (The Guardian, 2023-12-21T23:45:58+00:00)
What a difference two days make. Somehow Tuesday’s ludicrous, record-smashing, high-scoring entertainment was followed by a sequel on the same surface that
eventually delivered thrilling low-scoring entertainment, and a different result claimed in very different style. It was eventually won for West Indies with
four balls to spare and in the most unfitting of ways – with a massive six – by Shai Hope, again proving himself the right man for a run-chase.

So a series marked by stunning power hitting, roaring run rates and an unexpected midway transformation in England’s performances and prospects concluded with a
3-2 triumph for West Indies, who extended their supremacy over England at home to four series in three formats across nearly five years.

England assembled exactly the same players in exactly the same place and exactly the same situation – losing the toss, put in to bat – but this was an entirely
different performance.
</item 28>

<item 29>
West Indies v England: first T20 international – live (The Guardian, 2023-12-12T21:49:56+00:00)
13 Dec 2023 01.14 GMT Promising news – the rain seems to be tailing off and a rope is being dragged around the outfield to take off any excess water. I’ll bring
news as soon as it wafts over from Barbados to my sofa.



13 Dec 2023 01.00 GMT Rain stops play (West Indies 108-4 and require 64 runs off 44 balls) What’s all this then? Out of nowhere the heavens crack like an inky
brûlée and rain starts to pour. The players scurry off as the covers are hauled on. Crucially – West Indies are six runs ahead of the Duckworth Lewis Stern
rate. IF the rain doesn’t abate – and it looks heavy at the moment – then the home side will take the spoils.
</item 29>

<item 30>
West Indies v England: first T20 international – live (The Guardian, 2023-12-12T21:49:56+00:00)
13 Dec 2023 02.09 GMT West Indies win by 4 wickets! Andre Russell smashes the winning runs off Sam Curran! A length ball is spanked over point for a one bounce
four to give the home side the win, they go 1-0 up in the series.

Updated at 02.29 GMT

13 Dec 2023 02.07 GMT 18th over: West Indies 168-6 (Powell 31, Russell 25) Adil Rashid is recalled for his final over, can he turn the game back to England?
Nope. ANDRE RUSSELL SMASHES THE RASHID GOOGLY CLEAN OUT OF THE GROUND! Huge SIX! The big man even allows himself a coy smile. He enjoyed that one. A dot the
next ball is followed by a powerful drive all along the baize for four! Eleven in total off the over and West Indies now just need four runs.
</item 30>

<item 31>
West Indies v England: fifth and deciding men’s T20 cricket international – live (The Guardian, 2023-12-21T19:39:01+00:00)
6d ago 22.50 GMT 15th over: West Indies 99-4 (Hope 23, Powell 1) Rashid finishes with figures of 4-0-21-2. He’s had a great series: eight wickets at 15 with an
absurd economy rate of 6.26. But he’s going to end on the losing side.



6d ago 22.48 GMT WICKET! West Indies 95-4 (Rutherford c Curran b Rashid 30) Buttler brings back Rashid for his final over, knowing it’s now or never for
England, and gets an immediate reward. Rutherford smashes a drive towards short extra, where Curran dives to his left to take a superb catch. It’s not the
despair, Laura…
</item 31>

<item 32>
In the first West Indies–England T20I, Rehan Ahmed dismissed Nicholas Pooran for 13, taking a sharp caught-and-bowled chance after conceding 19 in his previous
over; West Indies were 100-3. The live report also noted a catch by Duckett to dismiss Shimron Hetmyer on his 100th T20I appearance.
</item 32>

<item 33>
West Indies clinch T20 series after Shai Hope edges hosts past England total (The Guardian, 2023-12-21T23:45:58+00:00)
Just as surely as when they came out on Tuesday facing an almost unachievable task, the outcome of the West Indies’ run chase seemed inevitable from the start.
With such a meagre target they needed little more than to keep their heads, and though both Topley and Sam Curran conceded only two with their final overs to
push the contest into its final over, that never looked in doubt.

skip past newsletter promotion Sign up to The Spin Free weekly newsletter Subscribe to our cricket newsletter for our writers' thoughts on the biggest stories
and a review of the week’s action Privacy Notice: Newsletters may contain info about charities, online ads, and content funded by outside parties. For more
information see our Newsletters may contain info about charities, online ads, and content funded by outside parties. For more information see our Privacy Policy
. We use Google reCaptcha to protect our website and the Google Privacy Policy and Terms of Service apply. after newsletter promotion

Quick Guide How do I sign up for sport breaking news alerts?
</item 33>

<item 34>
West Indies v England: first T20 international – live (The Guardian, 2023-12-12T21:49:56+00:00)
13 Dec 2023 01.55 GMT 16th over: West Indies 141-6 (Powell 26, Russell 4) Livingstone continues. Four singles off the first four balls keeps the pressure on the
West Indies. HOLD THAT THOUGHT. Rovman Powell crunches consecutive sixes down the ground with a shrug and swagger to make it sixteen off the over. The scales
tip once more, England need to do away with one or both of Powell and Russell – there’s no way they don’t win this for West Indies if they are there at the end.
31 needed from 24 balls.
</item 34>

<item 35>
West Indies v England: fifth and deciding men’s T20 cricket international – live (The Guardian, 2023-12-21T19:39:01+00:00)
6d ago 22.25 GMT ENGLAND REVIEW FOR LBW AGAINST RUTHERFORD! This looks really close. Rutherford pushed around a legbreak from Rashid and was hit on the pad in
front of middle and leg.



6d ago 22.24 GMT 9th over: West Indies 58-3 (Hope 11, Rutherford 2) Moeen replaces Rehan and rushes through a pretty good over, four singles from it. West
Indies are still on top but another wicket would make things very interesting.



6d ago 22.21 GMT WICKET! West Indies 54-3 (Charles c Buttler b Rashid 27) Adil Rashid strikes straight away. On this occasion it had nothing to do with his
bowling, but maybe a little to do with his aura. He accidentally bowled a very wide, dipping full toss to Charles, who clunked it low to Jos Buttler at short
extra cover.
</item 35>

<item 36>
West Indies v England: fifth and deciding men’s T20 cricket international – live (The Guardian, 2023-12-21T19:39:01+00:00)
In the episode, ‘ecky thump’ is a secret Lancastrian martial art using black puddings as a weapon. I’m not suggesting we go as far introducing black puddings
immediately. A phased withdrawal of the cricket bat will cause less fuss.” But what would you call The Hundred? Bloody Eck?

Updated at 22.00 GMT

6d ago 21.54 GMT WICKET! West Indies 20-1 (King c Buttler b Topley 3) One down, nine to go. Brandon King slogs Topley miles in the air towards mid-on, where
Buttler takes a simple catch. Jos Buttler takes the catch to dismiss Brandon King, and the first West Indies wicket is gone. Photograph: Randy Brooks/AFP/Getty
Images King traipses off the pitch.
</item 36>

<item 37>
West Indies v England: first T20 international – live (The Guardian, 2023-12-12T21:49:56+00:00)
Hetmyer danced out of his crease and got a good piece of the length ball but it flew flat and hard to Duckett on the midwicket sponge. And he does it on his
100th T20I appearance! 💯#BBCCricket #WIvENG pic.twitter.com/LYhUBtNnUj — Test Match Special (@bbctms) December 13, 2023

Updated at 01.02 GMT

13 Dec 2023 00.49 GMT WICKET! Pooran c & b Rehan Ahmed 13 (West Indies 100-3) Rehan back into the attack after his first over was minced for n n n n nineteen.
Got him! Pooran flicks back a full ball and Rehan takes a nifty catch tumbling away to his left. Shimron Hetymer is the new batter and he tucks a single into
the leg side to open his account.
</item 37>

<item 38>
West Indies v England: first T20 international – live (The Guardian, 2023-12-12T21:49:56+00:00)
13 Dec 2023 00.10 GMT 3rd over: West Indies 36-1 (Mayers 10, Hope 4) Shai Hope is the new man and digs out a Woakes yorker and somehow manages to crunch it away
down the ground for four. The replay of the Duckett catch is extremely enjoyable, Woakes owes him one for that as it was a poor ball outside off stump.



13 Dec 2023 00.07 GMT WICKET! Brandon King c Duckett b Woakes 22 (West Indies 32-1) Chris Woakes into the attack to replace the beleaguered Sam Curran. OH. MY.
LORDY. Ben Duckett flies to his left at backward point to pull off a spectacular diving catch off a full blooded cut shot from King. Stunner!
</item 38>

<item 39>
West Indies v England: fifth and deciding men’s T20 cricket international – live (The Guardian, 2023-12-21T19:39:01+00:00)
6d ago 22.45 GMT 14th over: West Indies 94-3 (Hope 19, Rutherford 30) West Indies are rushing towards a series victory. Rutherford hooks the new bowler Sam
Curran for six more, and there are 11 from the over in total. Rutherford has 30 from 23 balls, Hope 19 from 28. They’re playing their roles to perfection.



6d ago 22.40 GMT 13th over: West Indies 83-3 (Hope 17, Rutherford 21) Rehan Ahmed returns, perhaps in the hope of tempting Rutherford into one big shot too
many. Instead it’s Shai Hope, who is happily playing the anchor role, who faces five of the six deliveries. England are running out of time.
</item 39>

<item 40>
West Indies v England: first T20 international – live (The Guardian, 2023-12-12T21:49:56+00:00)
13 Dec 2023 02.36 GMT James Wallace That’s it from me this evening/morning. Time to haul myself out of the OBO armchair and skulk off for some kip. That was an
intriguing game and sets up this T20I series nicely. A real statement has been laid down by Rovman Powell and his men, West Indies were up against it early
doors with England crunching their way to 112-2 off the first ten overs but Jos Buttler’s side only managed to make 59 runs off the next ten, losing eight
wickets along the way. A total of 171 was thirty or more shy of where England would have liked to have ended up and so it proved as West Indies peeled up their
sleeves and showed how muscular their own batting card is – the home side cleared the ropes fourteen times compared to England’s six. Andre Russell and Rovman
Powell found the stands with ease at the business end of the match to get West Indies over the line with eleven balls remaining.
</item 40>

<item 41>
In the fifth and deciding men’s T20 between West Indies and England, West Indies were 30-1 after three overs, with Johnson Charles on 13 and Nicholas Pooran on
9. Pooran struck a six, then survived an apparent edge when England ran out of time to review. West Indies needed 103 from 17 overs. A reader jokingly suggested
rebranding T20 internationals as “Ecky Thump,” after a 1975 episode of *The
</item 41>

<item 42>
In the fifth and deciding West Indies–England men’s T20 international, West Indies were 20-1 at 21:54 GMT after Brandon King was caught by Jos Buttler off Reece
Topley for 3. The live blog also joked about the fictional Lancastrian martial art “ecky thump,” black-pudding weapons and what The Hundred might be called.
</item 42>

<item 43>
West Indies clinch T20 series after Shai Hope edges hosts past England total (The Guardian, 2023-12-21T23:45:58+00:00)
Often there is a sense as a tour enters its final days of thoughts turning to home, and perhaps the focus was not as laser-sharp as it might have been for this
game, determination less than absolute to grasp this opportunity to end England’s run of reverses in the Caribbean. Whatever the reason, the pyrotechnics that
rocketed England to victory in the two previous matches never sparked in this one. It took a fabulous delivery from Gudakesh Motie to end Phil Salt’s run of
absurd form with his score a modest 38, but some of the other wickets that fell during the period that defined England’s innings and the game seemed a little
careless.

In the fourth over Jos Buttler casually turned a Jason Holder delivery to fine leg, where Oshane Thomas was positioned, hands cupped. Harry Brook tried to
paddle-sweep Motie but sent the ball only a few feet into the air, giving Nicholas Pooran an easy catch.
</item 43>

<item 44>
West Indies v England: first T20 international – live (The Guardian, 2023-12-12T21:49:56+00:00)
That’s Rashid’s 99th T20I wicket – in truth it was a bit of a drag down but from the front of the hand so it skidded onto Mayers who didn’t time it and was
caught by Brook in the deep. England needed that BIG TIME. A masterclass from Rashid in the rest of the over, Nicholas Pooran is the new man and his clip for
one is the only run from the over. 8th over: West Indies 79-2 (Hope 19, Pooran 1)

Updated at 00.56 GMT

13 Dec 2023 00.28 GMT 7th over: West Indies 78-1 (Mayers 35, Hope 19) Rehan to Kyle Mayers. First ball is dragged down and launched over the midwicket boundary
for SIX. Pressure on the young leggie. What a shot! Mayers holds the pose as he lofts a supreme drive down the ground for SIX more. Brutal elegance.
</item 44>

<item 45>
West Indies v England: fifth and deciding men’s T20 cricket international – live (The Guardian, 2023-12-21T19:39:01+00:00)
6d ago 23.09 GMT 18.4 overs: West Indies 123-5 (Hope 37, Russell 3) Sam Curran concedes only one run from the first four balls of a superb penultimate over. The
ball is getting very wet, though, so there’s a short break in play while England call for a dry towel. West Indies need 10 from 8 balls.



6d ago 23.04 GMT 18th over: West Indies 122-5 (Hope 36, Russell 3) Jos Buttler gambles by continuing with Rehan Ahmed, who has been relatively expensive. It
doesn’t come off: Hope skims a back cut between short third and backward point for four to move the requirement back below a run a ball. It’s very hard to see
how England can with this now.
</item 45>

<item 46>
West Indies v England: fifth and deciding men’s T20 cricket international – live (The Guardian, 2023-12-21T19:39:01+00:00)
Nicholas Pooran looks glum as his bails go flying. Photograph: Ricardo Mazalán/AP

Updated at 22.15 GMT

6d ago 21.59 GMT 3rd over: West Indies 30-1 (Charles 13, Pooran 9) Nicholas Pooran strolls to the crease and launches his second ball over midwicket for six.
And why not. England thought he had edged the next ball to the keeper, though eventually they ran out of time to review. West Indies need 103 from 17 overs.
“Evening Rob,” says Kim Thonger. “Jolly exciting this game, in a damaged sort of way. It occurs to me perhaps T20 internationals need a complete rebrand. May I
propose we rename them Ecky Thump. The term was Introduced in Kung Fu Kapers, a 1975 episode of BBC comedy The Goodies.
</item 46>

<item 47>
West Indies v England: first T20 international – live (The Guardian, 2023-12-12T21:49:56+00:00)
The wicket has given Ahmed a confidence boost and he gets out of the over with three dots. 11th over: West Indies 101-3 (Hope 25, Hetmyer 1)



13 Dec 2023 00.43 GMT 10th over: West Indies 99-2 (Hope 25, Pooran 13) Rashid is given another after his excellent first over. The googly is spotted by Pooran
and driven down the ground handsomely for SIX! A glide behind point bring a single, Hope returns the favour with a flick into the leg side. A short ball is
panned into the deep by Pooran for a couple to end the over. Bon Jovi O’clock – West Indies need 73 from 60. Time for a quick slurp for the players and a
knuckle stretch for me. Is there anybody alive out there?!
</item 47>

<item 48>
West Indies v England: first T20 international – live (The Guardian, 2023-12-12T21:49:56+00:00)
We’ll be back to cover the second match in Grenada on Thursday, do join us for that. Until then, thank you and goodnight.

Updated at 02.36 GMT

13 Dec 2023 02.28 GMT Andre Russell is Player of the Match: In his first T20I in over two years he took 3-29 and smashed 29* off just 14 deliveries with the
game in the balance. He seems very pleased to be back in maroon. Life is so funny. Since when I got selected for the West Indies two weeks ago I’ve been
dreaming of being man of the match.”
</item 48>

<item 49>
West Indies v England: first T20 international – live (The Guardian, 2023-12-12T21:49:56+00:00)
13 Dec 2023 02.01 GMT 17th over: West Indies 157-6 (Powell 31, Russell 14) Tymal Mills is entrusted. Singles off the first two balls. Powell swipes a full ball
into the deep to collect a couple. SIX! Mills goes short and Powell gets a mighty top edge for a maximum! Fortune favours the brave, the Windies skipper gave
that everything and it could have gone anywhere. Mills sends one down the leg side – wide ball. Pressure on the bowler here… Shot! Short and wide from Mills and
sent to the fence with Swiss clock timing by Powell. Sixteen off the over, looking terminal for Buttler and co. 15 needed from 18 balls.
</item 49>

<item 50>
West Indies v England: first T20 international – live (The Guardian, 2023-12-12T21:49:56+00:00)
13 Dec 2023 00.37 GMT 9th over: West Indies 87-2 (Hope 23, Pooran 3) Will the wickets slow the Windies as they did England? Rehan is replaced by Tymal Mills who
starts with another wide. Rusty stuff so far from the southpaw seamer. That’s better – a series of slower balls and back of the hand trickery restricts Pooran
and Hope before the final ball is top edged over Buttler’s head for a one bounce four. West Indies need 85 from 66 balls.



13 Dec 2023 00.32 GMT WICKET! Kyle Mayers c Brook b Rashid 35 (West Indies 79-3) The sorcerer follows his apprentice and bags a wicket first ball!
</item 50>
=== END ITEM id=d81ebc21f0bb8b51 ===

=== ITEM id=ed6a90ad92081793 ===
Gold sentences and facts:
Sentence 0: Manchester United are out of Europe altogether after a limp display against Bayern at Old Trafford, where Kingsley Coman sealed a 1-0 win for Thomas Tuchel's side.
  Fact 0.0: Manchester United are out of Europe altogether.
  Fact 0.1: Manchester United gave a limp display against Bayern at Old Trafford.
  Fact 0.2: Kingsley Coman sealed a 1-0 win for Thomas Tuchel's side.
Sentence 1: Eventually, Alvaro Barreal’s 78th-minute goal ended any hope that Inter Miami had to complete a stunning playoff charge, and the defeat coupled with CF Montreal’s big 4-1 victory over Portland means Inter Miami are officially out of the postseason running.
  Fact 1.0: Alvaro Barreal scored a 78th-minute goal.
  Fact 1.1: Alvaro Barreal's 78th-minute goal ended any hope that Inter Miami had to complete a stunning playoff charge.
  Fact 1.2: Inter Miami suffered a defeat.
  Fact 1.3: CF Montreal won 4-1 over Portland.
  Fact 1.4: The defeat and CF Montreal's big 4-1 victory over Portland mean Inter Miami are officially out of the postseason running.

Retrieved items:
<item 1>
Manchester United face Galatasaray with high hopes but bad memories (The Guardian, 2023-11-27T22:30:42+00:00)
The match on Wednesday is not a knockout game but in truth the scenario is not much different. Defeat against Galatasaray would again end United’s Champions
League’s campaign prematurely while a win, assuming Copenhagen lose against Bayern Munich, would put qualifying for the latter stages back in their hands.
United will face the same atmosphere as they did 30 years ago because the home fans know victory would turn their subsequent trip to Denmark into a potential
shootout for who goes through with Bayern, with the achievement of knocking out a club with the storied history of United only adding to the pleasure.

In 1993 everyone was on a learning curve at United. It was their first return to Europe’s top table after an absence of 24 years. Much of the squad had won the
European Cup Winners’ Cup in 1990‑91 but this was a clear step up.
</item 1>

<item 2>
Manchester United out of Europe after defeat to Bayern Munich (The Independent - Sports, 2023-12-12T22:38:05+00:00)
It was already a drab game, with a muted crowd.

It didn’t help that Bruno Fernandes blazed United’s best opportunity over the bar after good work from Aaron Wan Bissaka. It looked like it was going to be one
of those games. It certainly wasn’t one of those big European nights at Old Trafford.

On 71 minutes, Bayern managed what they had been half-heartedly threatening all game. They also did it at near walking pace. Kingsley Coman had weaved his way
through the centre, for the ball to eventually be worked to Harry Kane. The English forward clipped an artful ball back through for Coman who finished
emphatically.

Kingsley Coman’s goal ensured Manchester United were knocked out of Europe (PA)

It was almost too easy for him. Why did Andre Onana stay so close to his line? If that sounds like the set-up for a joke… well, you can write your own
punchline.

This is the current reality for United.
</item 2>

<item 3>
Inter Miami vs FC Cincinnati live score, result, updates, highlights with Lionel Messi's MLS playoffs on line (Sporting News, 2023-10-07T21:30:00+00:00)
HALFTIME: Inter Miami 0-0 FC Cincinnati

Needing victory in this match to ensure they remain in the MLS playoff picture, Inter Miami completely dominated the confirmed 2023 regular season champs but
somehow did not manage to capitalize on their overwhelming pressure. Inter Miami were so unlucky not to cash in on multiple occasions, hitting the woodwork an
insane three times, all in the first 30 minutes. Lionel Messi may yet have a job to do tonight, currently available off the bench.

FC Cincinnati had one really good look that they missed as well but otherwise were on their heels the entire 45 minutes. Head coach Pat Noonan tells the
broadcast he feels FC Cincinnati had "a lack of courage on the ball" that half, "as bad as its been all year."

Elsewhere, Inter Miami will be nervous about other results from around the league.
</item 3>

<item 4>
European roundup: Bellingham helps Real Madrid go top while Bayern draw (The Guardian, 2023-09-30T21:17:47+00:00)
If you already have the Guardian app, make sure you’re on the most recent version.

In the Guardian app, tap the Menu button at the bottom right, then go to Settings (the gear icon), then Notifications.

Turn on sport notifications. Was this helpful? Thank you for your feedback.

“After the break, we were more compact and certainly more energetic, hungrier and more determined,” Milan’s coach, Stefano Pioli, told DAZN. “That is a great
sign when playing every three days and it was a fully deserved victory.”

Milan suffered a potential injury blow as the midfielder Ruben Loftus-Cheek limped off in the first half. “It would be a shame if we lost Ruben, he felt a
twinge near the groin area,” Pioli said. “Unfortunately, injuries tend to come when players are in good shape.”
</item 4>

<item 5>
Inter Miami vs FC Cincinnati live score, result, updates, highlights with Lionel Messi's MLS playoffs on line (Sporting News, 2023-10-07T21:30:00+00:00)
Messi, who had missed the last four games due to injury, returned to play 35 minutes off the bench, but by the time he stepped on the pitch, Inter Miami’s early
dominance in the match had come and gone. Messi played a part, but he was unable to fully change the tide of the game.

Eventually, Alvaro Barreal’s 78th-minute goal ended any hope that Inter Miami had to complete a stunning playoff charge, and the defeat coupled with CF
Montreal’s big 4-1 victory over Portland means Inter Miami are officially out of the postseason running.

The Sporting News followed the Inter Miami vs. FC Cincinnati match live, providing score updates, commentary and highlights as they happened.

MORE: Inter Miami playoff scenarios before potential do-or-die match against FC Cincinnati

Inter Miami vs FC Cincinnati final score

Score Goal scorers Inter Miami 0 – FC Cincinnati 1 Barreal (78')

Kickoff: 7:39 p.m.
</item 5>

<item 6>
Ten Hag’s Manchester United stand up and die at club stuck in the past tense | Barney Ronay (The Guardian, 2023-12-12T23:53:03+00:00)
We remember Onana also diving out of the way of the ball in Istanbul. Casemiro’s red card, lost leads in Manchester, Marcus Rashford unfairly convicted of a
venomous stamp in Copenhagen, when frankly, he’s just not that kind of semi-interested footballer.

And yet with both group games blank at half-time United were still just one goal away here from going through to the last 16, which really would have made for
an excellent punchline. It wasn’t to be. For all their own flaws Bayern are basically a good version of whatever it is United are attempting to piece together.
Kimmich‑Goretzka‑Musiala is an A grade version of Amrabat‑McTominay‑Fernandes. Manuel Neuer is the thing Onana is trying so earnestly to be. Bayern actually did
go ahead and sign Harry Kane.

Harry Kane (centre) and his Bayern Munich teammates applaud fans after their Champions League victory at Old Trafford.
</item 6>

<item 7>
Inter Miami vs FC Cincinnati live score, result, updates, highlights with Lionel Messi's MLS playoffs on line (Sporting News, 2023-10-07T21:30:00+00:00)
Arias, 4. Hagglund, 21. Miazga, 32. Murphy, 31. Barreal (Halsey, 81') — 5. Nwobodo, 10. Acosta (Badji, 88'), 93. Moreno (Kubo, 65') — 19. Vazquez (Pinto, 88'),
17. Santos (Boupendza, 46').

Inter Miami vs FC Cincinnati live updates, highlights, commentary

FULLTIME: Inter Miami 0-1 FC Cincinnati

Inter Miami are made to rue their early missed chances, as Alvaro Barreal's 78th-minute goal is enough to secure victory for FC Cincinnati.

In the process, Inter Miami are officially OUT of the MLS playoff race, as tonight's defeat coupled with CF Montreal's 4-0 victory over Portland are enough to
see them eliminated from contention.
</item 7>

<item 8>
Manchester United out of Europe after defeat to Bayern Munich (The Independent - Sports, 2023-12-12T22:38:05+00:00)
Sign up to Miguel Delaney’s Reading the Game newsletter sent straight to your inbox for free Sign up to Miguel’s Delaney’s free weekly newsletter Please enter a
valid email address Please enter a valid email address SIGN UP I would like to be emailed about offers, events and updates from The Independent. Read our
privacy notice Thanks for signing up to the

Football email {{ #verifyErrors }} {{ message }} {{ /verifyErrors }} {{ ^verifyErrors }} Something went wrong. Please try again later {{ /verifyErrors }}

Another infamous European night at Old Trafford. It should be a landmark low, but almost the most deflating element of this 1-0 defeat to Bayern Munich was how
grimly routine it all felt.

Manchester United, one of the grandest and richest names in this competition, have again gone out of the Champions League at the group stage. It is the third
time it has happened since Sir Alex Ferguson, meaning it’s their most common round of exit in that period.
</item 8>

<item 9>
Manchester United out of Europe after defeat to Bayern Munich (The Independent - Sports, 2023-12-12T22:38:05+00:00)
This is the current reality for United. They obviously have many more issues than the goalkeeper – as illustrated by the goal itself – but a strange season for
Ten Hag’s primary signing only continues. United’s problems meanwhile combined. There were so many errors leading to the goal, to go with all of those that have
characterised this entire European campaign.

That can now be talked about definitively, since it has been decisively ended. It is a low but just part of a decade of disappointment in the competition that
has seen this club rise to its most emotional heights.

This game never threatened to do that. United never threatened at all. They’d been involved in so many ludicrously chaotic matches that the biggest of all ended
up being a non-event.
</item 9>

<item 10>
Manchester United out of Europe after defeat to Bayern Munich (The Independent - Sports, 2023-12-12T22:38:05+00:00)
With United out of Europe, there are questions about Erik ten Hag’s ability to coach the team (AFP via Getty Images)

These are not the sounds we are used to hearing after that Champions League theme. Something does stir when the anthem is played at Old Trafford amid the
lights. Well, for most, that is, except the players.

This is why there are growing questions for Erik ten Hag himself, even if everyone is constantly keen to put it in a wider context.

Manchester United should not be performing like this on what is supposed to be the classic European night at Old Trafford. This just reminded that all they are
going to have for some time are their memories.

It was another utterly forgettable display.

Bayern, already through but perhaps looking to make a point after their own 5-1 defeat to Eintracht Frankfurt, didn’t even need to step it up to win. They were
quite low-intensity themselves, Kingsley Coman’s winning goal coming from the forward almost walking through the middle of their team.
</item 10>
=== END ITEM id=ed6a90ad92081793 ===
