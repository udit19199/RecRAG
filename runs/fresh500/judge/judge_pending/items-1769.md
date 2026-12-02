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

=== ITEM id=02a517e18a3ba78d ===
Gold sentences and facts:
Sentence 0: The current tour of India is not a multi-format series, but the defeat in the one-off Test marks Australia’s first loss in a four-day game since January 2014.
  Fact 0.0: The current tour of India is not a multi-format series.
  Fact 0.1: The defeat in the one-off Test was Australia's first loss in a four-day game since January 2014.
Sentence 1: This was one of the closest matches that have been played between these two sides, as Australia won the match by just one run.
  Fact 1.0: The match was one of the closest matches played between these two sides.
  Fact 1.1: Australia won the match by just one run.
Sentence 2: Australian Man-of-the-Match Steve Smith (105 runs in 93 balls) and Aaron Finch (81 runs in 116 balls) were the guiding forces in taking Australia to 328 runs for 7 wickets in 50 overs.
  Fact 2.0: Steve Smith was Australia's Man-of-the-Match.
  Fact 2.1: Steve Smith scored 105 runs in 93 balls.
  Fact 2.2: Aaron Finch scored 81 runs in 116 balls.
  Fact 2.3: Steve Smith and Aaron Finch were the guiding forces in taking Australia to 328 runs for 7 wickets in 50 overs.

Retrieved items:
<item 1>
IND vs AUS Head-to-Head Record in ODI World Cup: Check India vs Australia match stats in World Cup Finals and ODI series (Zee Business,
2023-11-18T13:02:06+00:00)
IND vs AUS Head-to-Head Record in ODI World Cup: It feels like a call back from the past, as two decades ago, these two goliaths—India and Australia—of the
cricketing world faced each other in the final of the ICC Men's ODI World Cup in Johannesburg, South Africa.

Also Read: India vs Australia World Cup Final Free Live Streaming: When and how to watch ICC World Cup 2023 Final IND vs AUS match live on Mobile apps, tv,
laptop, online

Once again, we are at the same stage as the two-time World Champions India will be locking horns against the five-time World Champions Australia for the finale
of the ICC Men's ODI World Cup 2023 on Sunday, November 19, at the Narendra Modi Stadium in Ahmedabad.
</item 1>

<item 2>
ICC World Cup 2023: India at Cricket World Cup semi-finals so far (Zee Business, 2023-11-11T19:12:00+00:00)
In reply, Mohinder Amarnath played a useful innings of 46, while Yashpal Sharma scored a fine 61.

Sandeep Patil played a fiery innings of 51 not out in just 32 balls as India stormed into semifinals for the first time, beating England by six wickets with 5.2
overs to spare.

Also Read: ICC World Cup 2023: List of centuries; Most tons in World Cup so far

1987 Reliance Cup, against England

Four years later, the World Cup was being played outside England for the first time, and it was India which was hosting it.

In a co-incidence, India was against England in the semi-finals once again, at the Wankhede Stadium, Mumbai, on November 5.

This time, England's Man-of-the-Match skipper Graham Gooch smashed 115 runs in 136 balls to lay a solid foundation for his team's fighting total of 254 for 6
wickets.
</item 2>

<item 3>
West Indies v England: fifth and deciding men’s T20 cricket international – live (The Guardian, 2023-12-21T19:39:01+00:00)
6d ago 22.37 GMT 12th over: West Indies 80-3 (Hope 15, Rutherford 20) England appeal unsuccessfully for caught behind when Rutherford misses a swipe at Rashid.
There’s only one review left and they decide not to risk it. A good job too; there was nothing on UltraEdge. Out of nothing Rutherford launches a full ball from
Rashid down the ground for six, almost knocking himself off his feet in the process. West Indies are managing an awkward chase pretty well.
</item 3>

<item 4>
ICC World Cup 2023 Most Runs and Wickets: Full List of top 10 batsmen and bowlers in 2023 edition of cricket World Cup, Know where Virat Kohli, Rohit Sharma,
Shami, Bumrah, rank (Zee Business, 2023-11-18T15:51:59+00:00)
ICC Men's ODI World Cup 2023 Most Runs and Wickets: With just the final of the ICC Men's ODI World Cup 2023 won by Australia beating India by six wickets on
Sunday, November 19, at Narendra Modi Stadium in Ahmedabad, the whole world is ready to witness who will be crowned the World Champions in the 50-over format of
the game. India defeated New Zealand by 70 runs in the first semi-final on Wednesday, November 15, at the Wankhede Stadium in Mumbai, and Australia beat South
Africa by three wickets in the second semi-final on Thursday, November 16, at the Eden Gardens in Kolkata.

During all these matches played, we witnessed some great knocks by the batter as well as some brilliant spells by the bowlers, which annihilated the opposition
and kept the audience in awe.
</item 4>

<item 5>
ICC World Cup 2023: India at Cricket World Cup semi-finals so far (Zee Business, 2023-11-11T19:12:00+00:00)
2023 World Cup, against New Zealand

To be played
</item 5>

<item 6>
West Indies v England: fifth and deciding men’s T20 cricket international – live (The Guardian, 2023-12-21T19:39:01+00:00)
6d ago 22.50 GMT 15th over: West Indies 99-4 (Hope 23, Powell 1) Rashid finishes with figures of 4-0-21-2. He’s had a great series: eight wickets at 15 with an
absurd economy rate of 6.26. But he’s going to end on the losing side.



6d ago 22.48 GMT WICKET! West Indies 95-4 (Rutherford c Curran b Rashid 30) Buttler brings back Rashid for his final over, knowing it’s now or never for
England, and gets an immediate reward. Rutherford smashes a drive towards short extra, where Curran dives to his left to take a superb catch. It’s not the
despair, Laura…
</item 6>

<item 7>
IPL 2024 Auction Live: Starc, Cummins in spotlight as Dubai set for ‘richie-rich’ carnival (Insidesport, 2023-12-18T23:30:00+00:00)
However, no one has yet breached 10 Cr mark.

1:39 PM: Manish Pandey goes unsold.

1:37 PM: Steve Smith is up now with a Rs 2 Cr base price.

1:37 PM: Karun nair goes unsold.

1:35 PM: Sunrisers Hyderabad pick up Travis Head for Rs 6.8 Cr.

1:30 PM: Travis Head breaches 6 Cr mark with SRH leading the bid fo rnow.

1:28 PM: Travis Head is up next and it’s direct contest between CSK and SRH.

Harry Brook: To DC for 4 Cr.

Travis Head: To SRH for 6.8 Cr

Karun Nair: Unsold

Manish Pandey: Unsold

Rovman Powell: RR for ₹7.4 Cr

Rilee Rossouw: Unsold

Steve Smith: Unsold

1:22 PM: Harry Brook goes to Delhi Capitals for Rs 4 Cr.
</item 7>

<item 8>
IPL 2024 Auction Live: Starc, Cummins in spotlight as Dubai set for ‘richie-rich’ carnival (Insidesport, 2023-12-18T23:30:00+00:00)
Also, the opening of the trade window could see some surprising moves.

9.20 AM: In great news for Delhi Capitals fans, Rishabh Pant will be part of the auction, and will make a comeback for next year’s IPL.

8.49 AM: In today’s auction, all eyes will be on Mitchell Starc, who could be back in the IPL fold after 2015. He could just be the biggest buy this time
around.

8.31 AM: Hello and welcome to our coverage of IPL 2024 Auctions. Who will attract the highest bid, who will go unsold? Find all the answers here at InsideSport.

The D-day is here! The Indian Premier League (IPL) 2024 auction is set to take place at Coca-Cola arena in Dubai on Tuesday. A total of 333 players will go
under the hammer. There are only 77 slots available including 30 overseas slots.

Auction Briefing ✅
</item 8>

<item 9>
ICC World Cup 2023: India at Cricket World Cup semi-finals so far (Zee Business, 2023-11-11T19:12:00+00:00)
India were playing their sixth semi-finals at a place where they played their first World Cup semi-final in 1983, Manchester. However, with a different team-
New Zealand.

Indian bowlers raised hopes when they restricted New Zealand to 239 for 8 in 50 overs with Bhuvneshwar Kumar taking three wickets.

Ross Taylor 74 runs (90 balls) and skipper Kane Willamson 67 runs (95 balls) were the top scorers for New Zealand. But Kiwi Man-of-the-Match bowler Matt Henry
sent openers KL Rahul and Rohit Sharma back to the pavilion soon, followed by the dismissal of Dinesh Karthik in the 10th over of India's innings.

With the Indian top-order failing, Ravindra Jadeja (77 runs in 59 balls) and wicketkeeper MS Dhoni (50 runs in 72 balls) tried to steady the Indian ship.

But once they fell, it was all over for India as they lost the battle by 18 runs.
</item 9>

<item 10>
West Indies v England: fifth and deciding men’s T20 cricket international – live (The Guardian, 2023-12-21T19:39:01+00:00)
Adil Rashid (right) celebrates the dismissal of Johnson Charles (left). Photograph: Randy Brooks/AFP/Getty Images

Updated at 22.43 GMT

6d ago 22.17 GMT 7th over: West Indies 51-2 (Charles 26, Hope 7) Rehan Ahmed’s first over disappears for 12. It started quite gently, with four singles and a
two off the first five balls, but then Charles clattered a no-nonsense straight six. “We’re not going to win this, Rob,” writes Guy Hornsby. “But I’m just here
to say I’m still watching for Woakes’ seam position and Rehan’s googly. That is all.”
</item 10>

<item 11>
ICC World Cup 2023 Most Runs and Wickets: Full List of top 10 batsmen and bowlers in 2023 edition of cricket World Cup, Know where Virat Kohli, Rohit Sharma,
Shami, Bumrah, rank (Zee Business, 2023-11-18T15:51:59+00:00)
4. Jasprit Bumrah, India

Bumrah has taken 20 wickets under his belt, conceding 373 runs. He also has the best economy rate in the whole tournament, with 4.06.

3. Dilshan Madushanka, Sri Lanka

Despite such a dreadful performance by the Sri Lankan side in this World Cup, Madhushanka managed to be in the top 2 on the highest wicket-takers list. He
picked up 21 wickets, conceding 525 runs.

2. Adam Zampa, Australia

Adam Zampa is having a World Cup to remember, as he is the highest wicket-taker for the Aussies. He picked up 23 wickets, in which there were three four-wicket
hauls, conceding 515 runs.

1.
</item 11>

<item 12>
When was the first Cricket World Cup? History, winners' list and tournament details ahead of 2023 men's ODI showpiece (Sporting News, 2023-10-01T23:10:05+00:00)
Both the host teams met in the semi-finals at Eden Gardens, Kolkata. India's poor performance sparked an unruly crowd to protest against the home team and Sri
Lanka was declared the winner by default, due to the halt in play.

Sri Lanka then went on to win the trophy that year, and they were back to try and defend it three years later in England, rather than the usual four-year cycle.

Following the 1996 event the ICC opted to try and revamp the schedule, with three years between events rather than four. But the move proved unpopular and 1999
was the only tournament to follow that pattern.

When was the last time India hosted the ODI Cricket World Cup?

The last time India welcomed the ODI Cricket World Cup was in 2011, when they were co-hosts with Sri Lanka and Bangladesh.

Pakistan were barred from hosting due to terrorist attacks on the Sri Lankan team when touring the country a couple of years prior to the World Cup.
</item 12>

<item 13>
When was the first Cricket World Cup? History, winners' list and tournament details ahead of 2023 men's ODI showpiece (Sporting News, 2023-10-01T23:10:05+00:00)
Country World Cup titles Years won Australia 5 1987, 1999, 2003, 2007, 2015 India 2 1983, 2011 West Indies 2 1975, 1979 England 1 2019 Sri Lanka 1 1996 Pakistan
1 1992

MORE: Complete ICC Cricket World Cup schedule and results from India

A 50-over ODI Cricket World Cup

The 1987 tournament saw two prime changes in the way the ODI World Cups were organised — a shift of venue from England to the Indian subcontinent, and games
being played in 50 overs instead of 60.

The change in the number of overs was attributed to shorter daylight hours in Asia in comparison to England.

The 1987 tournament also had a new winner in Australia, who went on to defeat England by seven runs.
</item 13>

<item 14>
IND vs AUS Head-to-Head Record in ODI World Cup: Check India vs Australia match stats in World Cup Finals and ODI series (Zee Business,
2023-11-18T13:02:06+00:00)
India, winning the toss, chose to bat first but crumbled within 125 runs in 41.4 overs. Brett Lee and Jason Gillespie picked up three wickets each for
Australia.

Matthew Hayden and Adam Gilchrist gave Australia a fiery start in the second innings as they reached the target in 22.2 overs, losing just one wicket. Australia
won the match by nine wickets, with 166 balls remaining.

2003, Final, ICC World Cup, Johannesburg

A memory that is still fresh in the minds of many Indians is the final of the 2003 World Cup. India, winning the toss, chose to bowl first, which turned out to
be a big mistake as Australia posted a target of 360 runs in 50 overs. Australian captain Ricky Ponting played a brilliant knock of 140 runs in 121 balls, along
with Damien Martyn, who scored 88 runs in 84 balls.
</item 14>

<item 15>
IND vs AUS Head-to-Head Record in ODI World Cup: Check India vs Australia match stats in World Cup Finals and ODI series (Zee Business,
2023-11-18T13:02:06+00:00)
India set a target of 248 runs after being bowled out in 55.5 overs. Yashpal Sharma scored 40 off 40 for India in that innings. Jeff Thompson and Rodney Hogg
picked up three wickets each for Australia.

Australia crumbled within 129 runs, with Roger Binny and Madan Lal picking up four wickets for India. India went on to win their first-ever ODI World Cup,
defeating the West Indies in the final.

1987, Match 3, Reliance World Cup, Chennai

This was the first time the World Cup was hosted outside of England. This was one of the closest matches that have been played between these two sides, as
Australia won the match by just one run. After batting first, Australia posted a target of 271 runs courtesy of a 110-run off-141-ball knock by Geoff Marsh.
</item 15>

<item 16>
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
</item 16>

<item 17>
ICC World Cup 2023 Most Runs and Wickets: Full List of top 10 batsmen and bowlers in 2023 edition of cricket World Cup, Know where Virat Kohli, Rohit Sharma,
Shami, Bumrah, rank (Zee Business, 2023-11-18T15:51:59+00:00)
Top 10 Bowlers of ODI World Cup 2023:

Rank Player Mat Wkts 1 Mohammed Shami (IND) 7 23 2 A Zampa (AUS) 11 23 3 D Madushanka (SL) 9 21 4 JJ Bumrah (IND) 11 20 5 G Coetzee (SA) 8 20 6 Shaheen Shah
Afridi (PAK) 9 18 7 M Jansen (SA) 9 17 8 RA Jadeja (IND) 11 16 9 Josh Hazlewood 11 16 10 MJ Santner (NZ) 10 16 11 BFW de Leede (NED) 9 16

*Still Bowling

10.
</item 17>

<item 18>
West Indies clinch T20 series after Shai Hope edges hosts past England total (The Guardian, 2023-12-21T23:45:58+00:00)
Just as surely as when they came out on Tuesday facing an almost unachievable task, the outcome of the West Indies’ run chase seemed inevitable from the start.
With such a meagre target they needed little more than to keep their heads, and though both Topley and Sam Curran conceded only two with their final overs to
push the contest into its final over, that never looked in doubt.

skip past newsletter promotion Sign up to The Spin Free weekly newsletter Subscribe to our cricket newsletter for our writers' thoughts on the biggest stories
and a review of the week’s action Privacy Notice: Newsletters may contain info about charities, online ads, and content funded by outside parties. For more
information see our Newsletters may contain info about charities, online ads, and content funded by outside parties. For more information see our Privacy Policy
. We use Google reCaptcha to protect our website and the Google Privacy Policy and Terms of Service apply. after newsletter promotion

Quick Guide How do I sign up for sport breaking news alerts?
</item 18>

<item 19>
ICC World Cup 2023: India at Cricket World Cup semi-finals so far (Zee Business, 2023-11-11T19:12:00+00:00)
India, one of the favourites to win the World Cup, were very much on the path to victory till Mohammad Azharuddin, who top-scored with 64 runs was at the
crease.

But with the fall of his wicket, the Indian lower order collapsed like a house of placards as India lost the match by 35 runs.

1996 Wills World Cup, against Sri Lanka

The 1996 Cricket World Cup is known for Sri Lanka's emergence as a cricketing power on the horizon of world cricket and the beginning of Sachin Tendulkar's
extraordinary dominance in batting history.

Playing in the first semi-final at the Eden Gardens in Kolkata on March 13, India were favourites again, and they raised their hopes when they managed to
restrict Sri Lanka to 251 for 8 in 50 overs despite Man-of-the-Match Aravinda de Silva's 66 and Roshan Mahanama's 58.
</item 19>

<item 20>
West Indies v England: fifth and deciding men’s T20 cricket international – live (The Guardian, 2023-12-21T19:39:01+00:00)
West Indies are off to a flyer.



6d ago 21.49 GMT 1st over: West Indies 7-0 (King 1, Charles 2) There’s some early inswing to the right-handers for Reece Topley. Brandon King survives an LBW
appeal first ball – it was missing leg – before another inswinger to Johnson Charles runs away for four leg-byes. Every boundary hurts when the target is so
low, even in the first over.



6d ago 21.45 GMT After a very short break, the players are back on the field.
</item 20>

<item 21>
IND vs AUS Head-to-Head Record in ODI World Cup: Check India vs Australia match stats in World Cup Finals and ODI series (Zee Business,
2023-11-18T13:02:06+00:00)
Shikhar Dhawan scored a blistering 117 runs off 109 balls, with Virat Kohli joining in with 82 runs off 77 balls. In the second innings, Indian bowlers bowled
out the Australian side within 316 runs, with Bhuvneshwar Kumar and Jasprit Bumrah picking up three wickets and Yuzvendra Chahal picking two as India won the
match by 36 runs.

2023, 5th Match, ICC Cricket World Cup, Chennai

The most recent clash between these two sides happened in this World Cup. Australia won the toss, chose to bat first, and posted a target of 200 runs as they
were bowled in 49.3 overs. David Warner scored 41 runs off 52 balls, and Steven Smith scored 46 runs off 71 balls in that innings.
</item 21>

<item 22>
ICC World Cup 2023: India at Cricket World Cup semi-finals so far (Zee Business, 2023-11-11T19:12:00+00:00)
India seamer Javagal Srinath took three top-order wickets, including Sanath Jayasuriya and Romesh Kaluwitharana.

Fans at the Eden Garden were cheering loudly till Tendulkar was at the crease.

But once he fell for 65 with the team at 98, India suffered one of the worst collapses in the batting history of the World Cups.

The crowd turned angry and hostile towards Sri Lanka, creating a ruckus at the stadium, and the match was interrupted.

With no respite from onlookers' side, umpires decided to call off the match when India were reeling at 120 for eight in 34.1 overs.

The long-lasting memories of the crowd's bad behaviour and a weeping Vinod Kambli returning to the pavilion are still fresh in the memories of the cricket fans
of that generation.
</item 22>

<item 23>
IPL 2024 Auction Live: Starc, Cummins in spotlight as Dubai set for ‘richie-rich’ carnival (Insidesport, 2023-12-18T23:30:00+00:00)
7:16 PM IST: Finn Allen is up next in the accelarated round. But he goes unsold.

7:12 PM IST: Remaining purse:

CSK: Rs 3.2 Cr

DC: Rs 16.85 Cr

GT: Rs 21.45 Cr

KKR: Rs 6.55 Cr

LSG: Rs 4.15 Cr

MI: Rs 7.95 Cr

PBKS: Rs 13.15 Cr

RR: Rs 90 L

RCB: Rs 6.75 Cr

SRH: Rs 3.4 Cr

7:12 PM IST: Mitchell Starc on playing under Shreyas Iyer.

“I am really excited to play under Shreyas Iyer captaincy. He understands his thought process. I’m really happy to finally back at the best league in the
world.”

7:10 PM IST: The last accelarated round is set to begin soon.
</item 23>

<item 24>
IPL 2024 Auction Live: Starc, Cummins in spotlight as Dubai set for ‘richie-rich’ carnival (Insidesport, 2023-12-18T23:30:00+00:00)
IPL 2024 Auction Live: The auction of the Indian Premier League (IPL) 2024 is slated to happen on December 19 in Dubai. Follow here for live updates.

IPL 2024 Auction is over. And it’s a record breaking day in IPL history. For the first time ever, two players have breached the Rs 20 Cr mark with Mitchell
Starc and Pat Cummins — two Australian pacers leading the money charts. Cummins went to Sunrisers Hyderabad for Rs 20.50 Cr but the record only lasted for 30
minutes as Kolkata Knight Riders broke the bank for Mitchell Starc, paying a whopping Rs 24.75 Cr. However, uncapped Indians such as Shubham Dubey and Sameer
Rizvi too stole the show, bagging big contracts for their performances in regional T20 leagues.

A total of 72 players including 30 overseas players were sold for Rs 230.45 Cr combined.
</item 24>

<item 25>
West Indies clinch T20 series after Shai Hope edges hosts past England total (The Guardian, 2023-12-21T23:45:58+00:00)
Often there is a sense as a tour enters its final days of thoughts turning to home, and perhaps the focus was not as laser-sharp as it might have been for this
game, determination less than absolute to grasp this opportunity to end England’s run of reverses in the Caribbean. Whatever the reason, the pyrotechnics that
rocketed England to victory in the two previous matches never sparked in this one. It took a fabulous delivery from Gudakesh Motie to end Phil Salt’s run of
absurd form with his score a modest 38, but some of the other wickets that fell during the period that defined England’s innings and the game seemed a little
careless.

In the fourth over Jos Buttler casually turned a Jason Holder delivery to fine leg, where Oshane Thomas was positioned, hands cupped. Harry Brook tried to
paddle-sweep Motie but sent the ball only a few feet into the air, giving Nicholas Pooran an easy catch.
</item 25>

<item 26>
West Indies v England: fifth and deciding men’s T20 cricket international – live (The Guardian, 2023-12-21T19:39:01+00:00)
Photograph: Randy Brooks/AFP/Getty Images King traipses off the pitch. Photograph: Randy Brooks/AFP/Getty Images

Updated at 22.14 GMT

6d ago 21.54 GMT 2nd over: West Indies 20-0 (King 3, Charles 13) Johnson Charles was playher of the match when West Indies beat England at the T20 World Cup 11
years ago. Charles walloped 84 off 56 balls that day, and he looks like he fancies something similar here. He pulls Woakes for a big six, albeit with a hint of
top-edge, and glides a boundary past short third man. West Indies are off to a flyer.
</item 26>

<item 27>
West Indies clinch T20 series after Shai Hope edges hosts past England total (The Guardian, 2023-12-21T23:45:58+00:00)
What a difference two days make. Somehow Tuesday’s ludicrous, record-smashing, high-scoring entertainment was followed by a sequel on the same surface that
eventually delivered thrilling low-scoring entertainment, and a different result claimed in very different style. It was eventually won for West Indies with
four balls to spare and in the most unfitting of ways – with a massive six – by Shai Hope, again proving himself the right man for a run-chase.

So a series marked by stunning power hitting, roaring run rates and an unexpected midway transformation in England’s performances and prospects concluded with a
3-2 triumph for West Indies, who extended their supremacy over England at home to four series in three formats across nearly five years.

England assembled exactly the same players in exactly the same place and exactly the same situation – losing the toss, put in to bat – but this was an entirely
different performance.
</item 27>

<item 28>
ICC World Cup 2023 Most Runs and Wickets: Full List of top 10 batsmen and bowlers in 2023 edition of cricket World Cup, Know where Virat Kohli, Rohit Sharma,
Shami, Bumrah, rank (Zee Business, 2023-11-18T15:51:59+00:00)
Mitch Santner, New Zealand

New Zealand's bowling has mostly depended on Santner, as he has been effective for the Kiwis on the turning tracks of India, as he picked up 16 wickets and
conceded 449 runs in 10 matches.

9. Josh Hazlewood, Australia

The Aussie pacer has been phenomenal with the new ball. He has created movements with the ball which the batters struggle to play. He picked up 16 wickets in 11
matches.

8. Ravindra Jadeja, India

Jadeja has been bowling some beautiful spells in this tournament for India, especially in the middle overs. He picked up 16 wickets, conceding just 398 at an
economy rate of 4.25 in 10 matches.

7.
</item 28>

<item 29>
UK View: ‘A bridge too far’ – Boycott, former greats tear into ‘dysfunctional’ Poms with World Cup defence all but dead (The Roar | Sports Writers Blog,
2023-10-26T23:01:13+00:00)
Hussain said post-match on Sky Sports that “back to back, I’ve not seen England play as badly as that”, adding that the team’s issues are less to do with the
frequently-criticised The Hundred or a lack of 50-over cricket in the build-up to the tournament as it is the sudden and collective loss of form of the English
batting order.

“If you walk in that dressing room now and asked them to put their hand on their heart and say, are you in good nick? I reckon maybe one or two could say that,”
Hussain said, later doubling down with a scathing editorial in the Daily Mail.

Advertisement

“They have all collapsed as a unit and their form has deserted them. Compare that to South Africa and their batting lineup, everyone’s in nick. You look at
India and their batting lineup, Rohit [Sharma], KL Rahul, Virat Kohli, Shubman Gill – all in nick.
</item 29>

<item 30>
West Indies v England: fifth and deciding men’s T20 cricket international – live (The Guardian, 2023-12-21T19:39:01+00:00)
6d ago 21.31 GMT 19th over: England 129-8 (Curran 9, Rashid 1) The hat-trick ball is another attempted yorker that Rashid flicks wide of Russell for a single.
He would have had three wickets in four balls had Hosein taken a tricky low chance at third man to dismiss Curran. Russell, who bowled really well, finishes
with two for 25.
</item 30>

<item 31>
West Indies v England: fifth and deciding men’s T20 cricket international – live (The Guardian, 2023-12-21T19:39:01+00:00)
6d ago 22.05 GMT 4th over: West Indies 34-2 (Charles 15, Hope 1) England needed early wickets to have a realistic chance of victory. One more in the Powerplay,
before they bring on Adil Rashid, would put them right back in the game.



6d ago 22.03 GMT WICKET! West Indies 33-2 (Pooran b Woakes 10) UltraEdge shows Pooran did edge that ball from Topley – but it doesn’t matter because Woakes has
got him! Pooran tried to ride the bounce of an awkward delivery that cramped him for room, took the inside of an angled bat and ricocheted onto the stumps.
Nicholas Pooran looks glum as his bails go flying.
</item 31>

<item 32>
West Indies v England: fifth and deciding men’s T20 cricket international – live (The Guardian, 2023-12-21T19:39:01+00:00)
6d ago 21.39 GMT The difference two days make Tuesday, Tarouba England 267-3, 19 sixes

Thursday, Taroura England 132 all out, five sixes

Updated at 21.45 GMT

6d ago 21.36 GMT WICKET! England 132 all out (Curran c Rutherford b Holder 12) Sam Curran clouts the next ball to long-off to end an increasingly miserable
England innings. They were 109 for four after 14 overs, and then the house fell down. West Indies need 133 to win the series.

Updated at 21.38 GMT

6d ago 21.33 GMT WICKET! England 132-9 (Rashid run out 1) Adil Rashid sacrifices himself, just like in the 2019 World Cup final, so that Curran can stay on
strike. Four balls remaining.
</item 32>

<item 33>
West Indies v England: fifth and deciding men’s T20 cricket international – live (The Guardian, 2023-12-21T19:39:01+00:00)
6d ago 22.25 GMT ENGLAND REVIEW FOR LBW AGAINST RUTHERFORD! This looks really close. Rutherford pushed around a legbreak from Rashid and was hit on the pad in
front of middle and leg.



6d ago 22.24 GMT 9th over: West Indies 58-3 (Hope 11, Rutherford 2) Moeen replaces Rehan and rushes through a pretty good over, four singles from it. West
Indies are still on top but another wicket would make things very interesting.



6d ago 22.21 GMT WICKET! West Indies 54-3 (Charles c Buttler b Rashid 27) Adil Rashid strikes straight away. On this occasion it had nothing to do with his
bowling, but maybe a little to do with his aura. He accidentally bowled a very wide, dipping full toss to Charles, who clunked it low to Jos Buttler at short
extra cover.
</item 33>

<item 34>
IND vs AUS Head-to-Head Record in ODI World Cup: Check India vs Australia match stats in World Cup Finals and ODI series (Zee Business,
2023-11-18T13:02:06+00:00)
For India, Ravindra Jadeja picked up three wickets, along with Kuldeep Yadav and Jasprit Bumrah picking up two each.

India was in a terrible position at the start of the second innings as both of the openers got out for a duck, and India lost three wickets for just two runs.

However, two brilliant and sensible innings by KL Rahul and Virat Kohli, where they scored 97 runs off 115 balls and 85 runs off 116 balls, took India to shore
as India won the match by six wickets.

Also Read: 2023 ICC World Cup: Virat Kohli vs Australia; know the ODI batting records and stats

Catch the latest stock market updates here. For all other news related to business, politics, tech, sports, and auto, visit Zeebiz.com.
</item 34>

<item 35>
ICC World Cup 2023 Most Runs and Wickets: Full List of top 10 batsmen and bowlers in 2023 edition of cricket World Cup, Know where Virat Kohli, Rohit Sharma,
Shami, Bumrah, rank (Zee Business, 2023-11-18T15:51:59+00:00)
7. Marco Jansen, South Africa

Standing at a staggering 6 feet 7 inches tall, Jansen has made full use of his height, and it was evident in his bowling too. The 23-year-old picked up 17
wickets in nine matches for the Proteas, conceding 450 runs.

6. Shaheen Shah Afridi, Pakistan

Afridi is the best bowler for Pakistan in this tournament, with 18 wickets and conceding 481 runs in nine matches.

5. Gerald Coetzee, South Africa

The 23-year-old Coetzee has picked up 20 wickets for the Proteas in eight matches, conceding 396 runs.

4.
</item 35>

<item 36>
UK View: ‘A bridge too far’ – Boycott, former greats tear into ‘dysfunctional’ Poms with World Cup defence all but dead (The Roar | Sports Writers Blog,
2023-10-26T23:01:13+00:00)
England’s hopes of defending their World Cup crown are in tatters – and we’re barely halfway through the 2023 tournament.

Second-last of ten on the table after a fourth abject loss in barely three weeks, this time by eight wickets and nearly 25 overs to spare against Sri Lanka
having been bowled out for a miserable 156 in Bengaluru, the 2019 champions are now only mathematically a chance of scraping through to the semi-finals.

They need not only to somehow turn their horrendous form around to win all four of their remaining matches, including an upcoming date with table-toppers and
tournament favourites India, but also to hope numerous other results, including Australia to lose at least two and probably three of its own four games, to
reach the knockout stage.

Facebook Twitter Whatsapp Reddit Email Share

As expected, the reaction from the UK, and from a swathe of English cricket greats, was scathing.
</item 36>

<item 37>
‘So used to seeing us winning’: Healy denies Aussie era ending after India loss, calls for more Tests (The Roar | Sports Writers Blog,
2023-12-24T22:28:25+00:00)
Three looming ODIs against India in the next week and three ensuing T20s will be the first showing of that, with the hosts also a rising force in the white-ball
game.

Advertisement

“Within our group we’re really comfortable with where we’re at, and the progression we’re on,” Healy said.

“Ultimately there’s a big T20 World Cup in Bangladesh towards the end of next year, that is a real carrot for us.

“These are the sort of big trophies that we’re wanting to win.

“And yes, every series in between now and then is important, but at the same time we’re building towards that World Cup.

“Maybe you can ask me that (supremacy) question at the end of the six white-ball games to see how we’re going and we can answer that.

“These next six games will probably give us a better indication about how we’re tracking but also what we might need to improve on.”
</item 37>

<item 38>
When was the first Cricket World Cup? History, winners' list and tournament details ahead of 2023 men's ODI showpiece (Sporting News, 2023-10-01T23:10:05+00:00)
Current cricketing powerhouse South Africa was banned at the time from international sport due to its policy of racial segregation under the Apartheid system,
and thus did not take part in the first ODI World Cup.

The West Indies won the first tournament and defended the title in the second World Cup in 1979, while India's first taste of glory came when they clinched the
trophy in 1983 by defeating the West Indies by 43 runs in the final.

ODI World Cup full list of winners and finals

Year Host Winner Runner-up Result 1975 England West Indies Australia West Indies won by 17 runs 1979 England West Indies England West Indies won by 92 runs 1983
England India West Indies India won by 43 runs 1987 India & Pakistan Australia England Australia won by seven runs 1992 Australia & New Zealand Pakistan England
Pakistan won by 22 runs 1996 Pakistan,
</item 38>

<item 39>
UK View: ‘A bridge too far’ – Boycott, former greats tear into ‘dysfunctional’ Poms with World Cup defence all but dead (The Roar | Sports Writers Blog,
2023-10-26T23:01:13+00:00)
Speaking after the match, Buttler admitted his team had been ‘short of our best by a very long way’, saying there is ‘no clear answer’ as to how to turn their
fortunes around.

“It’s incredibly tough, an incredibly disappointing tournament. As captain, you feel that a lot,” he said.

Advertisement

“We’ve been short of our best by a very long way. I’m disappointed for myself and the boys that we’ve not given a good account of ourselves… if there was one
golden nugget that we’re not doing then we’d pick that up.”

Sports opinion delivered daily

England’s tournament may only stay mathematically alive until Sunday evening (AEST), when they face the daunting challenge of tournament hosts India in Lucknow,
with defeat certain to end their semi-final chances for good.
</item 39>

<item 40>
ICC World Cup 2023 Most Runs and Wickets: Full List of top 10 batsmen and bowlers in 2023 edition of cricket World Cup, Know where Virat Kohli, Rohit Sharma,
Shami, Bumrah, rank (Zee Business, 2023-11-18T15:51:59+00:00)
He has one century and two fifties to his name in the World Cup.

7. Shreyas Iyer, India

Iyer is the backbone of the Indian middle order; these are the words of Head Coach Rahul Dravid. Iyer has provided good support to the team when needed, scoring
526 runs in 10 matches. He also has three fifties and two centuries to his name.

6. David Warner, Australia

One of the most destructive openers of the modern era, Warner has been providing great starts to Australian batting, scoring 528 runs in ten innings. His
highest score is 163 runs, along with two centuries and two fifties.

5. Daryl Mitchell, New Zealand

Mitchell has been a powerhouse for the Kiwis in the middle order, scoring 520 runs in nine matches.
</item 40>

<item 41>
UK View: ‘A bridge too far’ – Boycott, former greats tear into ‘dysfunctional’ Poms with World Cup defence all but dead (The Roar | Sports Writers Blog,
2023-10-26T23:01:13+00:00)
“Some of those cricketers on that park today would go in your best ever England white ball XI. It’s just been a bridge too far for most of them.

“What I don’t like is giving players a cop out… when we win the 50-over World Cup and the 20-over World Cup, aren’t they great? We’re brilliant. And when the
wheels come of it’s the structure. It’s the structure of English cricket, we’re a disgrace.

“We play 20-over cricket, we play 100-ball cricket, we don’t play enough 50-over cricket – how much 50-over cricket domestically has Virat Kohli played? Or
Heinrich Klaasen or anyone out here?

“That’s what’s made this great side over the last six years, travelling round the world playing T20 franchises. It’s such a lame excuse.”
</item 41>

<item 42>
‘So used to seeing us winning’: Healy denies Aussie era ending after India loss, calls for more Tests (The Roar | Sports Writers Blog,
2023-12-24T22:28:25+00:00)
“We would love to have another crack at it, show what we learned and put it into practice.”

Healy is realistic in conceding her wish is unlikely to be granted.

The last women’s Test series of more than one match was way back in 2006, while India had not hosted any red-ball cricket for nine years before this summer.

“The nature of the female game at the moment is it’s very white-ball dominant,” Healy said.

“Trying to fit it all in to the calendar and fitting all the white-ball games in seems to take precedence.

Advertisement

“But you take three one-day games out, and we could probably play two more Test matches.”

Australia’s captain is also insistent this Test should have formed part of a multi-format series, in the same way most top-tier women’s tours are now conducted.

While one Test, three ODIs and three T20s will be played, each are individual contests rather than an overarching series in the same way the Ashes is decided.
</item 42>

<item 43>
West Indies v England: first T20 international – live (The Guardian, 2023-12-12T21:49:56+00:00)
Russell at his best adds so much to West Indies's side. With him at 7, and Holder, Shepherd and Hosein to follow, West Indies bat incredibly deep — Tim Wigmore
(@timwig) December 12, 2023

Updated at 23.48 GMT

12 Dec 2023 23.46 GMT England all out 171! Tymal Mills gets a gossamer thin edge through to Pooran and England are all out with three deliveries to spare! What
a turnaround for West Indies who were staring down the barrel with England flying 77-0 after six overs.



12 Dec 2023 23.44 GMT WICKET! Rashid b Joseph 0 (England 170-9) Rashid goes to swipe Joseph in the final over and hacks the ball onto his timbers. England nine
down…
</item 43>

<item 44>
ICC World Cup 2023: India at Cricket World Cup semi-finals so far (Zee Business, 2023-11-11T19:12:00+00:00)
They moved into the last-four stage on the next two occasions when the World Cup was held in India, in 1987 and 1996.

India were in semi-finals in 2003 in South Africa.

Eight years later, they were again in last four at the 2011 World Cup as hosts, and repeated their feat in 2015, 2019, and 2023.

It means that in their last six World Cups, India have been in the semi-finals on five occasions.

Also Read: ICC Cricket World Cup 2023 semi-final schedule: India to play New Zealand in Mumbai; South Africa to face Australia in Kolkata; know venue, squads

In this write-up, ZeeBiz will take you through the memory lane of India's semifinal journey in the biggest cricket extravaganza in the world.
</item 44>

<item 45>
ICC World Cup 2023: India at Cricket World Cup semi-finals so far (Zee Business, 2023-11-11T19:12:00+00:00)
2003 World Cup, against Kenya

India were playing underdogs Kenya in the last-four stage match in Durban on March 20.

With Man-of-the-Match India skipper Sourav Ganguly scoring an unbeaten 111 runs in 114 balls and Man-of-the-Tournament Tendulkar scoring an 111-ball 83, India
comfortably scored 270 for four wickets in 50 overs.

In reply, Kenya were no match for Indian dominance, and barring their skipper Steve Tikolo, who top-scored with 56 runs, no Kenyan batsman could score more than
29 runs.

With Zaheer Khan taking 3 wickets in 9.2 overs for just 14 runs, India could easily beat Kenya by 91 runs.

Though India breezed into semi-finals easily, the tournament is also remembered for Kenya's best run in the World Cup as the team from a country with limited
cricket facilities and no proper grassroots structure could reach as far as semi-finals.
</item 45>

<item 46>
ICC World Cup 2023 Most Runs and Wickets: Full List of top 10 batsmen and bowlers in 2023 edition of cricket World Cup, Know where Virat Kohli, Rohit Sharma,
Shami, Bumrah, rank (Zee Business, 2023-11-18T15:51:59+00:00)
Mitch Marsh, Australia

In the absence of Travis Head, Marsh has played the role of opener with much responsibility for the Aussies, providing good starts as he accumulated 441 runs in
10 matches.

9. Rassie van der Dussen, South Africa

Rassie has been a support system for the Proteas in the middle order. Though sometimes inconsistent, he has accumulated 448 runs in 10 innings. He has two
centuries and two fifties under his belt in his campaign, with a high score of 133 runs.

8. KL Rahul, India

The Indian number five has been on great form scoring 452 runs giving great support to the Indian middle order. He has one century and two fifties to his name
in the World Cup.

7.
</item 46>

<item 47>
ICC World Cup 2023: India at Cricket World Cup semi-finals so far (Zee Business, 2023-11-11T19:12:00+00:00)
Also Read: IND vs NZ FREE Live Streaming: When and How to watch India vs New Zealand Cricket World Cup 2023 Semi-Final Match Live on Web, TV, mobile apps online

Also Read: AUS vs SA FREE Live Streaming: When and How to watch Australia vs South Africa Cricket World Cup 2023 Semi-Final Match Live on Web, TV, mobile apps
online

1983 Prudential Cup, against England

Having lost in the first round of the 1975 and 1979 World Cups, India were underdogs in the third World Cup, which was being held in England for the third
consecutive time.

However, in the World Cup, India wronged many of their critics, reaching semi-finals and playing against mighty hosts England in Manchester on June 22.

Skipper Kapil Dev struck three wickets while Roger Binny and Man-of-the-Match Mohinder Amarnath took two each as India restricted England to 213 all out in 60
overs.
</item 47>

<item 48>
‘So used to seeing us winning’: Healy denies Aussie era ending after India loss, calls for more Tests (The Roar | Sports Writers Blog,
2023-12-24T22:28:25+00:00)
The current tour of India is not a multi-format series, but the defeat in the one-off Test marks Australia’s first loss in a four-day game since January 2014.

But quizzed over whether the defeat suggested Australia’s unprecedented period of dominance was ending, Healy was defiant.

“It’s probably not even a blip,” Healy said.

Advertisement

“It (Test cricket) is a format where we’re not overly familiar with, in conditions that we’re not familiar with.

“I see more positives out of this and than any sort of negativity.

“There is always a lot of expectation and external noise about our team and how we’re performing.

“They are so used to seeing us winning, that I think, at times, they forget that we’ve actually seen quite a lot of change over the last 12 to 18 months.

“That kind of goes unnoticed external to our group.”

Australia have spoken about shifting their mindset in white-ball cricket after the losses in England, pursuing a more attacking approach.
</item 48>

<item 49>
UK View: ‘A bridge too far’ – Boycott, former greats tear into ‘dysfunctional’ Poms with World Cup defence all but dead (The Roar | Sports Writers Blog,
2023-10-26T23:01:13+00:00)
That shortage of runs has carried over to his patchy one day performances.

“Chris Woakes is an excellent bowler of swing and seam on English type pitches. His record abroad is poor as he does not have the pace or guile for flat batting
surfaces. It is not the lad’s fault. He was selected but how could people picking the squad go against all the statistics.”

Advertisement

However, Boycott isn’t blaming captain Jos Buttler for the team’s woes, saying the skipper has an impossible job pulling together a ‘dysfunctional squad of
players’ and that not even a ‘miracle man’ would have much of a prayer of salvaging any pride from the wreckage in India.

“Too many people are criticising the captaincy of Buttler and judging him against the captaincy of Eoin Morgan when England won the World Cup four years ago,”
he wrote.
</item 49>

<item 50>
West Indies clinch T20 series after Shai Hope edges hosts past England total (The Guardian, 2023-12-21T23:45:58+00:00)
That made it 70 for four and the game was one ball into its ninth over, at which point Liam Livingstone and Moeen Ali had to focus for a while on disaster
prevention rather than entertainment.

Gudakesh Motie is embraced his his West Indies teammates after dismissing England’s in-form Phil Salt. Photograph: Randy Brooks/AFP/Getty Images

Suddenly bowlers were energised by the prospect of posting, for a change, less-than-humiliating figures. Akeal Hosein’s were outstanding, his four overs going
for just 20 and bringing the wickets of Will Jacks and Moeen, undone by a relay catch on the boundary after combining with Livingstone to add 40 for the fifth
wicket. Livingstone followed precisely two overs later, prodding the ball limply back into the hands of Motie, at which point things really fell apart, the last
five wickets surrendered in 20 balls for just 11 runs.
</item 50>

<item 51>
IPL 2024 Auction Live: Starc, Cummins in spotlight as Dubai set for ‘richie-rich’ carnival (Insidesport, 2023-12-18T23:30:00+00:00)
He was outstanding in UP T20 League.

05:20 PM IST: Right handed Suresh Raina Sameer Rizvi is up and it’s a bidding war between CSK and GT.

05:20 PM IST: Manan Vohra, Sourav Chauhan and Priyansh Arya go unsold.

05:17 PM IST: Time for the uncapped players. Subham Dubey joins Rajasthan Royals for 5.8 crore after intense bidding war between DC and RR.

05:07 PM IST: And we are back after an hour break. We are ready for the second phase of the auction.

04:00 PM IST: The capped players are done and now it is time for a break.

3:56 PM IST: Adil Rashid is up next. And he remains unsold.

3:55 PM IST: Spinners set is up next.
</item 51>

<item 52>
IND vs AUS Head-to-Head Record in ODI World Cup: Check India vs Australia match stats in World Cup Finals and ODI series (Zee Business,
2023-11-18T13:02:06+00:00)
Mohammad Azharuddin scored a brilliant 93 runs off 102 balls for India.

1996, Match 19, Wills World Cup, Mumbai

This match can be considered one of the most exciting matches played between these two sides. Australia batted first and posted a target of 259 runs in 50
overs, courtesy of a brilliant 126 runs off 135 balls by Mark Waugh. Venkatesh Prasad and Venkatapathy Raju picked up two wickets each for India.

India batted well courtesy of Sachin Tendulkar, who made a brilliant 90 runs off 84 balls, along with Sanjay Manjrekar, who scored 62 runs off 91 balls.
However, India was bowled out within 242 runs in 48 overs. Damien Fleming took five wickets for Australia as Australia won the match by 16 runs.
</item 52>

<item 53>
IND vs AUS Head-to-Head Record in ODI World Cup: Check India vs Australia match stats in World Cup Finals and ODI series (Zee Business,
2023-11-18T13:02:06+00:00)
Mohammad Azharuddin and Maninder Singh picked up three wickets for India.

1992, Match 12, Benson & Hedges World Cup, Brisbane

The game in which the rain spoiled not just the match but India's winning chances as they lost by just one run as revised target. Australia set a target of 237
runs in 50 overs, losing nine wickets in the process. Dean Jones scored 90 runs off 108 balls for Australia. Kapil Dev and Manoj Prabhakar picked up three
wickets each for India. In the second innings, rain interrupted play after 16.2 overs. The revised target was recalculated to 236 off 47 overs. India needed 5
runs off 4 balls. However, India was bowled out due to two run-outs on the very last ball. Mohammad Azharuddin scored a brilliant 93 runs off 102 balls for
India.
</item 53>

<item 54>
IPL 2024 Auction Live: Starc, Cummins in spotlight as Dubai set for ‘richie-rich’ carnival (Insidesport, 2023-12-18T23:30:00+00:00)
9:05 PM IST: It’s a wrap. A total of Rs 230.45 Cr have been spent for 72 players combined.

9:00 PM IST: Sourabh Chauhan to RCB for Rs 20 L

9:00 PM IST: South African Nandre Burger goes to RR for Rs 50 L

8:59 PM IST: Avinash Rao Aravely to CSK for 20 L

8:54 PM IST: Abid Mushtaq to RR for 20 L.

8:54 PM IST: Swastik Chikara goes to DC and with that Rishabh Pant & Co complete the squad.

8:51 PM IST: English bowler Gus Atkinson goes to KKR for Rs 1 Cr.

8:50 PM IST: Mohammad Nabi has a new home at Mumbai Indians for Rs 1.5 Cr.
</item 54>

<item 55>
‘So used to seeing us winning’: Healy denies Aussie era ending after India loss, calls for more Tests (The Roar | Sports Writers Blog,
2023-12-24T22:28:25+00:00)
Australia had taken the trophy used from the multi-format 2021-22 series against India to be contested, only to be told by authorities that system would not be
used.

“I sit here disappointed that we couldn’t win the Test match,” Healy said.

“But at the end of the day, we weren’t necessarily playing for points, we weren’t playing for overall series points for a trophy.

“It does make it a little bit of a novelty in a sense.

Advertisement

“The fact that it sort of feels meaningless to a sense is really disappointing to me. But in saying that we are disappointed that we couldn’t get ourselves over
the line.”

© AAP
</item 55>

<item 56>
‘So used to seeing us winning’: Healy denies Aussie era ending after India loss, calls for more Tests (The Roar | Sports Writers Blog,
2023-12-24T22:28:25+00:00)
Advertisement

Healy called for Australia’s Test series in India to be extended to three matches their loss, their first in 11 Tests against India.

The hosts easily chased down 75 in the fourth innings on Sunday.

All out for 209 in their first innings, Australia looked far more confident in their second effort of 261 despite the wicket showing more signs of wear.

And Healy believes three-Test tours of India would provide a better match-up between the two sides.

“It would create a real contest over three games,” Healy said.

“That would be an unbelievable experience for our group, and probably a true test of of both sides’ abilities.

Advertisement

“The one-off Test, India playing in their home conditions, you’d expect them to be heavy favourites.

“But the way we tried to adapt and continue to learn throughout the four days was really impressive.

“We would love to have another crack at it, show what we learned and put it into practice.”
</item 56>

<item 57>
When was the first Cricket World Cup? History, winners' list and tournament details ahead of 2023 men's ODI showpiece (Sporting News, 2023-10-01T23:10:05+00:00)
ODI World Cup kits, white ball introduction

Held in Australia and New Zealand, the 1992 World Cup saw a number of landmark moments.

That tournament was the first in which teams wore coloured kits, while it also saw the introduction of the white ball, changes in fielding rules, day/night
matches and the inclusion of South Africa in the event for the first time following the end the Apartheid regime.

After a slow and disappointing start to their year, Pakistan made an historic comeback in the tournament to eventually win the trophy by defeating England in
the final.

READ: ICC sends 2023 World Cup trophy into space

The 1999 World Cup and a three-year gap

The 1996 tournament was jointly hosted by India and Sri Lanka, and will go down in history as one of the most controversial episodes in the game.

Both the host teams met in the semi-finals at Eden Gardens, Kolkata.
</item 57>

<item 58>
IND vs AUS Head-to-Head Record in ODI World Cup: Check India vs Australia match stats in World Cup Finals and ODI series (Zee Business,
2023-11-18T13:02:06+00:00)
India fought well, courtesy of two well-made 70s by Krishnamachari Srikkanth and Navjot Singh Sidhu. Unfortunately, India was bowled out in 49.5 overs with 269
runs on the board. Craig McDermott took four wickets for Australia.

1987, Match 15, Reliance World Cup, Delhi

This is the second time India has met Australia in this World Cup, with India winning this one by 56 runs. India batting first set a target of 290 runs courtesy
of four half-centuries by Sunil Gavaskar, Navjot Singh Sidhu, Dilip Vengsarkar, and Mohammad Azharuddin. Australia was bowled out within 233 runs, with David
Boon scoring 62 off 59 balls. Mohammad Azharuddin and Maninder Singh picked up three wickets for India.
</item 58>

<item 59>
IPL 2024 Auction Live: Starc, Cummins in spotlight as Dubai set for ‘richie-rich’ carnival (Insidesport, 2023-12-18T23:30:00+00:00)
CSK: Akash Singh, Ambati Rayudu, Ben Stokes, Bhagath Varma, Dwaine Pretorius, Kyle Jamieson, Sisanda Magala, Subhranshu Senapati.

10.40 AM: There will be a lot of teams that will be eyeing the English players, but then they won’t be available for the playoffs. This could go against them in
bagging a big contract.

10.10 AM: Kaushal Tambe (Maharashtra) and Sahil Dhiwan (Rajasthan) have been added to the list of players to go under the hammer. South African Nandre Burger
moved to capped players list.

9.43 AM: Here are some things to know. Out of the 77 players that can be bought, only 30 are reserved for overseas players. Also, the opening of the trade
window could see some surprising moves.
</item 59>

<item 60>
UK View: ‘A bridge too far’ – Boycott, former greats tear into ‘dysfunctional’ Poms with World Cup defence all but dead (The Roar | Sports Writers Blog,
2023-10-26T23:01:13+00:00)
Against Sri Lanka, they were once again exposed.

“Too many of our guys just want to play crash, bang wallop all the time irrespective of the type of pitch or opposition. Again not smart.”

The brunt of Boycott’s criticism of England’s team composition was directed at the continued struggles of Jonny Bairstow, who has averaged just 25.2 this
tournament, and all-rounder Chris Woakes, whose nightmare campaign continued against Sri Lanka with figures of 0/30 from six overs and a fourth-ball duck.

“Bairstow has struggled since his horrific injury [breaking his leg 12 months ago],” Boycott wrote.

“I have said before I believe Jonny came back too soon and was short of fitness and match practice. In the recent five Ashes Tests his keeping at Lord’s was
poor with missed chances and he made only three significant batting scores out of nine innings.
</item 60>

<item 61>
IND vs AUS Head-to-Head Record in ODI World Cup: Check India vs Australia match stats in World Cup Finals and ODI series (Zee Business,
2023-11-18T13:02:06+00:00)
Also Read: IND vs AUS World Cup 2023 Final: Weather Forecast, Pitch Report at Narendra Modi Stadium Ahmedabad ahead of India vs Australia clash

This is the fourth time that India has qualified for the ODI World Cup final, whereas for Australia, it is their eighth time. India faced Australia a total of
13 times in the ODI World Cups, with the Aussies dominating with eight wins. However, India has won the last two matches, most recently in the league fixture of
the 2023 World Cup in Chennai.
</item 61>

<item 62>
West Indies clinch T20 series after Shai Hope edges hosts past England total (The Guardian, 2023-12-21T23:45:58+00:00)
A wicket once so true turned untrustworthy and they struggled to a score of 132, less than half the 267 to which they had joyously motored just 48 hours
previously. And though the home side’s response was anything but overwhelming, neither was the result ever in significant doubt.

“We’ve had some high-scoring games, but the last game was almost the complete opposite of what happened here,” Reece Topley said. “We were probably just under
par with the first-innings score but with the ball we were excellent, pushed them right to the end. I think it’s been an amazing series. Both teams have played
some unbelievable cricket. I was so excited turning up today, because it was basically a final and those are the games you want to play in and be on the right
side of. The bottom line is you want to win this series, I want to win every series I can for England.”
</item 62>

<item 63>
IND vs AUS Head-to-Head Record in ODI World Cup: Check India vs Australia match stats in World Cup Finals and ODI series (Zee Business,
2023-11-18T13:02:06+00:00)
Australia batted first and posted a target of 261 runs courtesy of a 104-run knock of 118 balls by their captain, Ricky Ponting, with the loss of six wickets in
the process.

In the second innings, Sachin Tendulkar, Yuvraj Singh, and Gautam Gambhir scored three half-centuries as India changed down the target within 47.4 overs, losing
5 wickets in the process.

India went all the way to lift their second ODI World Cup trophy, defeating Sri Lanka in the finals.

2015, 2nd Semi-Final, ICC Cricket World Cup, Sydney

Australia got their revenge for the 2011 quarterfinals in this World Cup as they defeated India by 95 runs. Australia posted a target of 329 runs, losing seven
wickets in the process.
</item 63>

<item 64>
THE GREATEST! Boks beat All Blacks in instant classic to claim record FOURTH RWC in controversial, dramatic final (The Roar | Sports Writers Blog,
2023-10-28T21:06:03+00:00)
Advertisement

Robertson will have an almighty task on his hand, with multiple generational players including Dane Coles, Sam Whitelock, Brodie Retallick and Aaron Smith to
call time on their international careers. Others like Ardie Savea, Mo’unga, Beauden Barrett and Shannon Frizell will also head to Japan.

While Foster didn’t want to take anything away from the Springboks’ win, he said the game had some issues to sort out regarding the officiating.

“I’m proud of our guys, to go down to that red card so early and fight our way back and give ourselves a chance is pretty special,” the departing All Blacks
coach said.

“I don’t think it went wrong in any clear [place on the pitch], it was a real arm wrestle, both teams have their moment, incredibly proud of the way we fought
and to get within a whisker of pulling it off is heart-breaking.
</item 64>

<item 65>
West Indies v England: fifth and deciding men’s T20 cricket international – live (The Guardian, 2023-12-21T19:39:01+00:00)
Updated at 23.20 GMT

6d ago 23.16 GMT I suppose it’s appropriate that it ended with a six, the 120th of the series. Hope played a gem of an innings there, calmly anchoring West
Indies in an increasingly nervous chase with a run-a-ball 43. England fought admirably to defend a below-par total; but for Hope, they would probably have done
it.

Updated at 23.17 GMT

6d ago 23.14 GMT WEST INDIES WIN THE SERIES 3-2! 19.2 overs: West Indies 133-6 (Hope 43, Holder 4) That’s it! Hope pings Woakes over extra cover for six to seal
another series victory for West Indies! West Indies’ Shai Hope (right) celebrates with Jason Holder after hitting a six to win the match by 4 wickets.
</item 65>

<item 66>
‘So used to seeing us winning’: Healy denies Aussie era ending after India loss, calls for more Tests (The Roar | Sports Writers Blog,
2023-12-24T22:28:25+00:00)
Alyssa Healy has rejected any suggestion Australia’s stranglehold on international women’s cricket is slipping, saying their Test loss to India is barely a blip
on the team’s record.

Australia stumbled to their first Test defeat to India by eight wickets in Mumbai on Sunday, after being outplayed by the hosts in foreign spinning conditions.

The loss comes after one of the more difficult periods for the Australian side in the past six years, with the retirements of Meg Lanning and Rachael Haynes.

Facebook Twitter Whatsapp Reddit Email Share

After winning their fourth straight global ICC event earlier this year in the 50-over World Cup, Australia retained the Ashes via a drawn multi-format series in
England in July.

That tour included losing four of six white-ball matches, with Australia’s win in the Test enough to have them level on points with England and hold onto the
trophy.
</item 66>

<item 67>
West Indies v England: fifth and deciding men’s T20 cricket international – live (The Guardian, 2023-12-21T19:39:01+00:00)
6d ago 23.36 GMT Jos Buttler’s reaction We probably didn’t adapt quickly enough with the bat – I thought 16o w0uld have been a decent score on a used wicket. It
was a fantastic bowling effort; we did well to hang in the game as long as we did. Phil Salt has had a brilliant series. We found out lots about ourselves as a
team. [On the stop-clock experiment] It was only in the last game that we really noticed it. It’s good to keep the game moving.



6d ago 23.19 GMT England’s miserable white-ball year ends with another series defeat. Plenty of good has come from this series, though, most notably the
performance of Phil Salt. While there are a few slots to fill, most notably at No3, they are in reasonable shape ahead of nexr year’s World Cup.
</item 67>

<item 68>
IND vs AUS Head-to-Head Record in ODI World Cup: Check India vs Australia match stats in World Cup Finals and ODI series (Zee Business,
2023-11-18T13:02:06+00:00)
Also Read: ICC Cricket World Cup 2023 Prize Money: How much finalists, semi-finalists, and other teams will win at ODI World Cup

Also Read: ICC ODI Cricket World Cup 2023, Winners List from 1975 to 2023: A look back to the history of the ODI World Cup

Plenty of wounds are still to be healed for India, as the defeat in the 2003 final against Australia still feels fresh. It is only time to tell if the Aussies
will repeat history or if it will be India who will write history by winning their third ODI World Cup.
</item 68>

<item 69>
Comeback kings Richmond take the AFLW points in Cairns (The Age, 2023-10-20T23:51:34+00:00)
Geelong coach Daniel Lowther said the strong winds made it hard for his side to clear the ball out of their defensive 50-metre zone and to move the ball with
any certainty around the ground.

Loading “At one point the rain hit our box, it was flowing,” Lowther said. “Both teams had to fight in the conditions, but it didn’t help the game. “Our marking
contest wasn’t too flash, our ground ball representation was a bit hit and miss, so our defence were under a bit more pressure than they should have been, but
they fought back really well,” Lowther said. Collingwood next play a Sydney line-up including former Magpies star Chloe Molloy, while Geelong will take on
Richmond at Ikon Park.

Dockers spoil Saints’ finals hopes Fremantle recorded a comfortable 24-point win yesterday to bring an abrupt end to St Kilda’s four-game streak and dash their
AFLW finals hopes. J’Noemi Anderson is tackled by a group of Dockers.
</item 69>

<item 70>
IND vs AUS Head-to-Head Record in ODI World Cup: Check India vs Australia match stats in World Cup Finals and ODI series (Zee Business,
2023-11-18T13:02:06+00:00)
Damien Fleming took five wickets for Australia as Australia won the match by 16 runs.

1999, 1st Super, ICC World Cup, The Oval

The Australian dominance continued in this World Cup as well, as they defeated India by 77 runs. Australia posted a target of 283 runs in 50 overs courtesy of a
brilliant 83 of 99 balls by Mark Waugh.

India had an early batting collapse but was stabilised by a sensible 100 off 138 balls by Ajay Jadeja. Robin Singh also scored 75 runs off 94 balls. However,
India was bowled out within 205 runs in 48.2 overs. Glenn McGrath picked up three wickets for Australia, with Damien Fleming and Steve Waugh picking up two
each.

2003, Match 11, ICC World Cup, Centurion

This was India's biggest batting collapse in the history of the ODI World Cup.
</item 70>

<item 71>
UK View: ‘A bridge too far’ – Boycott, former greats tear into ‘dysfunctional’ Poms with World Cup defence all but dead (The Roar | Sports Writers Blog,
2023-10-26T23:01:13+00:00)
Leading the charge was the always outspoken Sir Geoff Boycott, who wrote in The Telegraph that the team were paying the price for poor preparation in the
lead-up to the World Cup, as well as shoddy team selection extending back to The Ashes earlier this year.

“It is an old saying: “By failing to prepare, you prepare to fail”,” Boycott wrote.

“History shows that England rarely bat well in India where the ball spins. Our guys are okay on flat pitches but if it turns they have a problem.

“So the best way to try and overcome that would have been for our squad of players to get to India early and play four or five warm-up matches. What did England
do?

Advertisement

Plan only two warm-up games with one getting rained off. Not smart planning… batting and bowling against stiff opponents sharpens your game and puts you on your
mettle. Against Sri Lanka, they were once again exposed.
</item 71>

<item 72>
IPL 2024 Auction Live: Starc, Cummins in spotlight as Dubai set for ‘richie-rich’ carnival (Insidesport, 2023-12-18T23:30:00+00:00)
12:35 PM IST: A recap of the purse remaining:

IPL Auction Remaining Purse

Royal Challengers Bangalore (RCB): ₹23.25 crore

Chennai Super Kings (CSK): ₹31.4 crore.

Mumbai Indians (MI): ₹17.25 crore.

Gujarat Titans (GT): ₹38.15 crore

Lucknow Super Giants (LSG): ₹13.15 crore

Kolkata Knight Riders (KKR): ₹32.7 crore

Rajasthan Royals (RR): ₹14.5 crore

Delhi Capitals (DC): ₹28.9 crore

Punjab Kings (PBKS): ₹29.1 crore

Sunrisers Hyderabad (SRH): ₹34 crore

12:25 PM IST:

12.17 PM: One of the most talked-about players is Josh Hazlewood, who might not be available till the last leg of the tournament. Will the teams target him?
</item 72>

<item 73>
UK View: ‘A bridge too far’ – Boycott, former greats tear into ‘dysfunctional’ Poms with World Cup defence all but dead (The Roar | Sports Writers Blog,
2023-10-26T23:01:13+00:00)
It’s such a lame excuse.”

Atherton described the England players as looking ‘dazed and shell-shocked, unable to comprehend what has befallen them’, and wrote in The Times that the Sri
Lankan defeat officially represented the ‘end of an era’ for English white-ball supremacy.

Advertisement

“Each defeat, now four in five matches, has chipped away at the confidence of a group of players at the end of a cycle,” Atherton wrote.

“No batsman looks in any kind of form. Every player has been used; some discarded and used again. They lost faith in their all-rounder strategy before the South
Africa match, making three changes, and then went back to it here, making three more.

“Players sense uncertainty in decision-making – and there has been a lot of uncertainty.

“It was hard to think that they could put in a worse performance than in Mumbai but they managed it with the bat in Bengaluru.”
</item 73>

<item 74>
IND vs AUS Head-to-Head Record in ODI World Cup: Check India vs Australia match stats in World Cup Finals and ODI series (Zee Business,
2023-11-18T13:02:06+00:00)
Australia posted a target of 329 runs, losing seven wickets in the process. Steven Smith scored a brilliant 105 runs off 93 balls, with Aaron Finch supporting
the innings with an 81-run knock of 116 balls. Umesh Yadav picked up four wickets for India. India crumbled within 233 runs in 46.5 overs. MS Dhoni was the
highest scorer for the Indian side in that match, with 65 runs off 65 balls.

James Faulkner picked up three wickets for Australia, with Mitchell Johnson and Mitchell Stark taking two wickets each.

Australia went all the way to lift their fifth ODI World Cup trophy, defeating New Zealand in the final.

2019, Match 14, ICC Cricket World Cup, The Oval

India took their revenge in this World Cup as they annihilated the Australian bowlers by posting a target of 353 runs in 50 overs.
</item 74>

<item 75>
IPL 2024 Auction Live: Starc, Cummins in spotlight as Dubai set for ‘richie-rich’ carnival (Insidesport, 2023-12-18T23:30:00+00:00)
8:47 PM IST: LSG complete their roster with Arshad Khan for Rs 20 L

8:45 PM IST: Mujeeb Ur Rahman has been recalled and he will be a KKR player for Rs 2 Cr.

8:45 PM IST: Lockie Ferguson goes to RCB at base price for Rs 2 Cr

8:44 PM IST: Steve Smith goes unsold again.

8:40 PM IST: PBKS finally win the bidding war for Rs 9 Cr.

8:40 PM IST: Rilee Rossouw has been recalled and it’s a bidding war between DC and PBKS. The bid has already crossed 5 Cr.

8:38 PM IST: Manish Pandey returns to KKR at base price of Rs 50 L.

8:35 PM IST: Karun Nair has been recalled and has been unsold again.

8:35 PM IST: Last round of auction is coming up and it will be a short and crisp round.
</item 75>

<item 76>
IPL 2024 Auction Live: Starc, Cummins in spotlight as Dubai set for ‘richie-rich’ carnival (Insidesport, 2023-12-18T23:30:00+00:00)
Will the teams target him?

12.10 PM: As per a BCCI directive, all the IPL venues can’t hold any domestic game in February, and need to hand over the stadium to teams in first week of
March.

12.07 PM: Meanwhile, the IPL 2024 window starts on March 22. An early start to the tournament might force Ranji Trophy venues to shift.

12.04 PM: Harshal was released by RCB, but in the VHT, he got 18 wickets in 10 matches and scored 183 runs too. So, he would be considered for an all-rounder
role.

12.01 PM: Will the Vijay Hazare Trophy performances have an impact on the bidding? Will Harshal Patel get a bid? Will he be trusted with bowling in the death
overs again? We’ll find out in no time.
</item 76>

<item 77>
Where to watch England vs South Africa: Live stream, TV channel, lineups, odds for 2023 Rugby World Cup semifinal (Sporting News, 2023-10-20T22:00:05+00:00)
The Springboks have done it tough, too, having already faced two of the tournament favourites on their way to the semi-finals. Comfortable defeats of Scotland,
Romania and Tonga couldn't mask the disappointment of the 13-8 loss to Ireland, which consigned South Africa to second in Pool B. However, with Ireland sent
home by the All Blacks in the quarters, the Bokke showed their World Cup mettle to edge the hosts 29-28 at the Stade de France, sneaking past Les Bleus in one
of the best games of rugby you're ever likely to see.
</item 77>

<item 78>
ICC World Cup 2023 Most Runs and Wickets: Full List of top 10 batsmen and bowlers in 2023 edition of cricket World Cup, Know where Virat Kohli, Rohit Sharma,
Shami, Bumrah, rank (Zee Business, 2023-11-18T15:51:59+00:00)
Here is the list of the top 10 batsmen and bowlers in this edition of the ODI World Cups—

Top 10 Batsmen of ODI World Cup 2023:

Rank Player Mat Runs 1 V Kohli (IND) 11 765 2 RG Sharma (IND) 11 597 3 Q de Kock (SA) 10 594 4 R Ravindra (NZ) 10 578 5 DJ Mitchell (NZ) 10 552 6 DA Warner
(AUS) 11 535 7 SS Iyer (IND) 11 530 8 KL Rahul (IND) 11 452 9 HE van der Dussen (SA) 10 448 10 MR Marsh (AUS) 10 441

*Still Batting

10.
</item 78>

<item 79>
West Indies v England: fifth and deciding men’s T20 cricket international – live (The Guardian, 2023-12-21T19:39:01+00:00)
6d ago 22.45 GMT 14th over: West Indies 94-3 (Hope 19, Rutherford 30) West Indies are rushing towards a series victory. Rutherford hooks the new bowler Sam
Curran for six more, and there are 11 from the over in total. Rutherford has 30 from 23 balls, Hope 19 from 28. They’re playing their roles to perfection.



6d ago 22.40 GMT 13th over: West Indies 83-3 (Hope 17, Rutherford 21) Rehan Ahmed returns, perhaps in the hope of tempting Rutherford into one big shot too
many. Instead it’s Shai Hope, who is happily playing the anchor role, who faces five of the six deliveries. England are running out of time.
</item 79>

<item 80>
ICC World Cup 2023: India at Cricket World Cup semi-finals so far (Zee Business, 2023-11-11T19:12:00+00:00)
India moved to finals and beat Sri Lanka to win their second World Cup title.



2015 World Cup, against Australia

India were playing against Australia in the second semi-final of the 2015 World Cup in Sydney on March 26. Australia outplayed India in almost all departments
of the game.

Australian Man-of-the-Match Steve Smith (105 runs in 93 balls) and Aaron Finch (81 runs in 116 balls) were the guiding forces in taking Australia to 328 runs
for 7 wickets in 50 overs.

In reply, India needed a few big innings, but apart from skipper MS Dhoni (65 runs in 65 balls), Shikhar Dhawan (45 runs in 34 balls), and Ajinkya Rahane (44
runs in 68 balls), the batting order collapsed miserably as India lost the match by 95 runs.



2019 World Cup, against New Zealand

The cricket World Cup returned to England for the fifth time.
</item 80>

<item 81>
West Indies v England: fifth and deciding men’s T20 cricket international – live (The Guardian, 2023-12-21T19:39:01+00:00)
It would have been four but for an outstanding stop from Rehan Ahmed.



6d ago 23.12 GMT 19th over; West Indies 124-6 (Hope 37, Holder 1) Holder is almost run out first ball! He took a very dodgy single to mid-off and was well short
of the crease when Curran just failed to gather Rashid’s throw. Nine to win from six balls, Chris Woakes to bowl them.



6d ago 23.10 GMT WICKET! West Indies 123-6 (Russell c Livingstone b Curran 3) Oh my. Russell slugs a low full toss straight down the throat of Livingstone at
long-on, and England – who have been behind the game throughout this innings – are again dreaming of an improbable victory. West Indies need 10 from 7 balls.
</item 81>

<item 82>
ICC World Cup 2023 Most Runs and Wickets: Full List of top 10 batsmen and bowlers in 2023 edition of cricket World Cup, Know where Virat Kohli, Rohit Sharma,
Shami, Bumrah, rank (Zee Business, 2023-11-18T15:51:59+00:00)
2. Rohit Sharma, India

The Indian captain has been on an all-out attack since the start of the World Cup campaign. He has smashed a total of 597 runs in 11 matches with one century
and three fifties so far.

1. Virat Kohli, India

One of the best batsmen that ever graced the sport of cricket, Virat Kohli, is at the top with 765 runs in 11 matches. He has five fifties and three centuries
to his name, with the highest score of 117 runs.
</item 82>

<item 83>
Comeback kings Richmond take the AFLW points in Cairns (The Age, 2023-10-20T23:51:34+00:00)
If the Lions had lost, they were at risk of falling out of the top four with second-season side Essendon chasing their spot. Last season’s best and fairest Ally
Anderson said her side loved playing at its training ground in Springfield, which it has made a fortress, and work well in hot conditions . “It was really hot.
It was a grind… But yeah, it was a good finish,” Anderson told Fox Footy post-game. “Every week that we play here, every time that we play here, we get better
and better. So, it was just a matter of time before we finally got the first win and then it hopefully [will] open the floodgates a bit.”

The Lions next play St Kilda before taking on the reigning premiers Melbourne in the final round. After this weekend, they have staked their claim as being
premiership contenders again. Adelaide will play top-four side North Melbourne next weekend before 18th-placed Western Bulldogs.
</item 83>

<item 84>
ICC World Cup 2023: India at Cricket World Cup semi-finals so far (Zee Business, 2023-11-11T19:12:00+00:00)
2011 World Cup, against Pakistan

Fans from India and Pakistan wouldn't have expected a better occasion than a World Cup for the meeting of two teams.

The World Cup returned to India after 1996, and India and Pakistan were facing each other in the second semi-final at the IS Bindra Stadium in Mohali on March
30.

Man-of-the-Match Tendulkar rose to the occasion, scoring 85 runs for India.

Virender Sehwag scored 38 while Suresh Raina remained unbeaten on 36 as India scored 260 for 9 in 50 overs.

Pakistan seamer Wahab Riaz took 5 for 46 in 10 overs. In reply, Pakistan batsmen Misbah-ul-Haq (56 runs) and Mohammad Hafeez (43 runs) showed some resistance
from Pakistan, but in lack of a big innings lower down the order hit Pakistan's prospects badly as they were all out for 231 runs in 49.5 overs.
</item 84>

<item 85>
Liverpool vs Everton begins epic Saturday with World Cup semi-final as well as Chelsea vs Arsenal – and it could end with a bang (TalkSport,
2023-10-20T21:34:28+00:00)
talkSPORT will have updates from all the action in Paris as England take on the Springboks from 8:00pm

9 Owen Farrell will be looking to inspire England to victory against the Springboks Credit: Getty

Over in India, England's Cricket World Cup hopes hang by a thread after their latest shock defeat to Afghanistan.

They will be boosted by the news that Ben Stokes is fit for the match after he picked up a hip injury five days before the tournament.

But victory for England could scarcely be more crucial.

Having also lost to New Zealand in their opener, their chances of finishing in the top four and progressing to the semi-finals are looking dubious.

But South Africa, despite winning their first two games, suffered a shock defeat to the Netherlands in their most recent match - a sign for England that the
Proteas can be beaten.
</item 85>

<item 86>
When was the first Cricket World Cup? History, winners' list and tournament details ahead of 2023 men's ODI showpiece (Sporting News, 2023-10-01T23:10:05+00:00)
India & Sri Lanka Sri Lanka Australia Sri Lanka won by seven wickets 1999 England Australia Pakistan Australia won by eight wickets 2003 South Africa Australia
India Australia won by 125 runs 2007 West Indies Australia Sri Lanka Australia won by 53 runs (DLS) 2011 India, Sri Lanka & Bangladesh India Sri Lanka India won
by six wickets 2015 Australia & New Zealand Australia New Zealand Australia won by seven wickets 2019 England & Wales England New Zealand England won on
boundary count after a Super Over

Who has won the most ODI Cricket World Cups?

Australia are the most successful nation in ODI World Cup history, with India and the West Indies chasing them.
</item 86>

<item 87>
West Indies clinch T20 series after Shai Hope edges hosts past England total (The Guardian, 2023-12-21T23:45:58+00:00)
Amid the wider theme of transformation Adil Rashid’s excellence remains constant. The 35-year-old, who rose to the top of the T20 bowling rankings for the first
time on Wednesday, took two wickets and conceded just 21 while Topley was even better, also claiming a pair of victims but conceding only 17. England take
plenty of positives from this series, but the result was not one.
</item 87>

<item 88>
ICC World Cup 2023 Most Runs and Wickets: Full List of top 10 batsmen and bowlers in 2023 edition of cricket World Cup, Know where Virat Kohli, Rohit Sharma,
Shami, Bumrah, rank (Zee Business, 2023-11-18T15:51:59+00:00)
His high score was 130 runs in this campaign, and he provided good support from time to time whenever the team needed it.

4. Rachin Ravindra, New Zealand

The biggest find of this year's World Cup has to be this 23-year-old all-rounder, Rachin Ravindra. Ravindra has smashed three centuries and two fifties in this
campaign and accumulated a total of 578 runs in 10 matches.

3. Quinton de Kock, South Africa

A pivotal part of the South African top-order, de Kock has been a phenomenal batter, scoring 594 runs in 10 matches. de Kock has the most number of centuries in
this tournament, with four so far.

2.
</item 88>

<item 89>
IPL 2024 Auction Live: Starc, Cummins in spotlight as Dubai set for ‘richie-rich’ carnival (Insidesport, 2023-12-18T23:30:00+00:00)
We’ll find out in no time.

11.56 AM: Dubai’s Coca-Cola Arena

11.54 AM: Message Coming in for Sourav Ganguly

Will miss being at the auctions today but have no doubt that under the leadership of Kiran and @SGanguly99 we will build a very strong squad for @IPL – all the
best @DelhiCapitals – I know a lot of hard work has gone into today — Parth Jindal (@ParthJindal11) December 19, 2023

11.47 AM: If Aakash Chorpa is to be believed, Coetzee could get well over INR 10 cr.

11.45 AM: With only 77 slots to fill, who do you think will attract the biggest bid?

11.06 AM: Here are the released players from CSK, would they go for Rachin?
</item 89>

<item 90>
West Indies v England: fifth and deciding men’s T20 cricket international – live (The Guardian, 2023-12-21T19:39:01+00:00)
6d ago 22.57 GMT WICKET! West Indies 113-5 (Powell c Rashid b Topley 8) England haven’t given this up. Powell edges Topley to short third man, where Rashid
takes a smart low catch to his left. West Indies need 20 from 21 balls. Reece Topley (right) celebrates the dismissal of Rovman Powell. Photograph: Randy
Brooks/AFP/Getty Images

Updated at 23.07 GMT

6d ago 22.54 GMT 16th over: West Indies 112-4 (Hope 29, Powell 8) Hope, who is playing an exemplary innings, opens the face to steer Rehan for his first
boundary. Rehan has struggled as the series has progressed, an d later in the over Powell muscles him over long-on for six. West Indies are 21 runs away from a
hat-trick of T20 series wins this year: South Africa away, India and England at home.
</item 90>

<item 91>
UK View: ‘A bridge too far’ – Boycott, former greats tear into ‘dysfunctional’ Poms with World Cup defence all but dead (The Roar | Sports Writers Blog,
2023-10-26T23:01:13+00:00)
“Morgan’s England team was a finely tuned machine with everyone knowing their role and most of them at the top of their form… all Morgan had to do was pull the
strings of a great unit of cricketers and he did it well, but my Mum could have captained that lot.

“On the other hand Jos has a dysfunctional squad of players. Poorly selected, poorly prepared, not a settled team, many not sure of their roles, patchy form,
confidence wobbly and to cap it all England’s best two and most influential white-ball players have not been available.”

Boycott’s voice was added to by former England Test captains Nasser Hussain and Michael Atherton, who have both decried the sudden decline of the team’s
previously dominant white-ball set-up, having entered the World Cup as reigning ODI and T20I champions.
</item 91>

<item 92>
Comeback kings Richmond take the AFLW points in Cairns (The Age, 2023-10-20T23:51:34+00:00)
It was the Western Bulldogs’ eighth loss in a row, and their biggest-ever defeat, and they have just two rounds left to clinch a win this season. They next play
17th-placed West Coast and then top-four side North Melbourne. For the Swans, however, the victory has them challenging for a top-eight spot alongside the likes
of Gold Coast, Geelong, Collingwood, St Kilda and Carlton.

The Swans, who went winless in their debut season last year, were propelled to victory by a Chloe Molloy masterclass. After a five-goal second term, which
included a four-minute burst of three majors, Sydney had already brought up their largest score in an AFLW game by halftime. Swan Chloe Molloy celebrates a
goal. Credit: AFL Photos / Getty Images The Bulldogs held their own in the last quarter, but the damage had already been done. The total was also the biggest
the Dogs have conceded in their history, topping the 83 Melbourne kicked against them in round three.
</item 92>

<item 93>
ICC World Cup 2023: India at Cricket World Cup semi-finals so far (Zee Business, 2023-11-11T19:12:00+00:00)
ICC World Cup 2023: Rohit Sharma-led India are playing Netherlands in their ninth ICC World Cup 2023 round-robin match at the M Chinnaswamy Stadium in Bengaluru
on Sunday (November 12, 2023). India have already booked a place in semi-finals, thrashing Sri Lanka by 302 runs at the Wankhede Stadium in Mumbai on November
2, 2023. India will face New Zealand in the ongoing World Cup semi-final match at the Wankhede Stadium in Mumbai on Wednesday (November 15). This is the seventh
time India have entered into the last-four stage of the 50-over World Cup.

Also Read: ICC Cricket World Cup 2023 Prize Money: How much finalists, semi-finalists, and other teams will win at ODI World Cup

India first entered semifinals of the World Cup at the 1983 Prudential Cup in England, where they emerged as the tournament winners.
</item 93>

<item 94>
THE GREATEST! Boks beat All Blacks in instant classic to claim record FOURTH RWC in controversial, dramatic final (The Roar | Sports Writers Blog,
2023-10-28T21:06:03+00:00)
Minutes later and Kolisi was off, as he cannoned into Savea. He would later return, much to the anger of the New Zealanders in the crowd who were calling for
justice.

Sensing an opportunity to strike against 14 men, the All Blacks kicked for the corner on a couple occasions out wide. It came back to haunt them, as their
usually silky and composed skill sets failed them.

That much was true when the TMO intervened after Smith thought he had a try in his final Test, but an error at the lineout cancelled out the five-pointer.

Advertisement

Eventually the All Blacks did have a try, as Mark Telea, the All Blacks’ best and biggest attacking threat all night, managed to get on the outside and draw in
two defenders before offloading to Beauden Barrett. But Mo’unga missed the conversion to leave them trailing by a point.
</item 94>

<item 95>
ICC World Cup 2023 Most Runs and Wickets: Full List of top 10 batsmen and bowlers in 2023 edition of cricket World Cup, Know where Virat Kohli, Rohit Sharma,
Shami, Bumrah, rank (Zee Business, 2023-11-18T15:51:59+00:00)
1. Mohammad Shami, India

Shami announced his return to the World Cup with a bang, picking a fifer in the very first match he played for India. He has picked up 24 wickets so far in just
six matches, conceding just 257 runs. He has picked up three five-wicket hauls including a seven-wicket haul against New Zealand in the semi-final on Wednesday,
November 15 at the Wankhede Stadium in Mumbai.

Catch the latest stock market updates here. For all other news related to business, politics, tech, sports, and auto, visit Zeebiz.com.
</item 95>

<item 96>
When was the first Cricket World Cup? History, winners' list and tournament details ahead of 2023 men's ODI showpiece (Sporting News, 2023-10-01T23:10:05+00:00)
The 2011 World Cup was a tournament of many firsts: Australia's streak of remaining unbeaten in 35 World Cup matches was broken when they were defeated by
Pakistan. They hadn't lost a game since the 1999 tournament.

It was also the first time two Asian teams were in the finals, as India became the first country to win a World Cup at

home by defeating Sri Lanka in the decider.

After a prolonged drought of ICC trophies, India are favourites to bring the trophy home again this time in 2023.
</item 96>

<item 97>
When was the first Cricket World Cup? History, winners' list and tournament details ahead of 2023 men's ODI showpiece (Sporting News, 2023-10-01T23:10:05+00:00)
The heart and soul of ICC Championships — the ODI Men's Cricket World Cup — will be held in India from October 5 to November 19.

Organised every four years by the International Cricket Council (ICC), the event is one of the most viewed sporting tournaments in the world.

Here we take a look at the history of the competition, and some of the landmark moments that have helped make the World Cup what it is today.

MORE: Who will win the World Cup? Make your prediction and bet here (selected territories)

When was the first ODI Cricket Word Cup?

England hosted the inaugural ODI World Cup back in 1975, and held the event the following three times too.

Initially, the game was played in cricket whites and with a red ball instead of a white ball.

Eight teams were a part of that inaugural tournament — India, Pakistan, England, Australia, West Indies, New Zealand and a composite team from East Africa and
Sri Lanka.
</item 97>

<item 98>
THE GREATEST! Boks beat All Blacks in instant classic to claim record FOURTH RWC in controversial, dramatic final (The Roar | Sports Writers Blog,
2023-10-28T21:06:03+00:00)
But Mo’unga missed the conversion to leave them trailing by a point.

That lone point would prove the difference, as the Springboks celebrated a remarkable victory by a remarkable side.
</item 98>

<item 99>
IND vs AUS Head-to-Head Record in ODI World Cup: Check India vs Australia match stats in World Cup Finals and ODI series (Zee Business,
2023-11-18T13:02:06+00:00)
Also Read: IND vs AUS ICC World Cup 2023 Awards Winners List: ICC Player of the Match, ICC Player of the Tournament, Golden Bat and Golden Ball

Here are all the details you need to know about India vs Australia head-to-head in the ODI World Cups—

1983, Match 11, Prudential World Cup, Nottingham

India met with Australia for the very first time in this World Cup and lost the match by 162 runs. Australia posted a target of 321 runs courtesy of a brilliant
110 runs off 131 balls by Trevor Chappell. Kapil Dev took a fifer in that innings. India crumbled within 158 runs, with Ken MacLeay picking up six wickets for
Australia.

1983, Match 23, Prudential World Cup, Chelmsford

India got their revenge in the very same World Cup, as they defeated the Australian side by 118 runs.
</item 99>

<item 100>
IND vs AUS Head-to-Head Record in ODI World Cup: Check India vs Australia match stats in World Cup Finals and ODI series (Zee Business,
2023-11-18T13:02:06+00:00)
This innings, by Ponting, had famously created the conspiracy that he had Spring in his bat.

India gave up a tough fight, with Virender Sehwag making 82 runs off 81 balls and Rahul Dravid also scoring 47 runs off 57 balls. However, the lack of support
from the other batters led to India being bowled out within 234 runs. Brett Lee and Andrew Symonds took two wickets each as Australia lifted the World Cup for
the third time.

Also Read: India vs Australia, World Cup final in 2003 vs 2023: Can India change the course of history in the final?

2011, 2nd Quarter-Final, ICC Cricket World Cup, Ahmedabad

After so much dominance by the Australian side in the World Cups against India, India finally got their revenge in this World Cup as they defeated them by five
wickets.
</item 100>
=== END ITEM id=02a517e18a3ba78d ===
