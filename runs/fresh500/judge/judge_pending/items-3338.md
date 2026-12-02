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

=== ITEM id=863afe3968747ad2 ===
Gold sentences and facts:
Sentence 0: IPL 2024 Auction Live: The auction of the Indian Premier League (IPL) 2024 is slated to happen on December 19 in Dubai.
  Fact 0.0: The IPL 2024 auction is live.
  Fact 0.1: The auction of the Indian Premier League (IPL) 2024 is slated to happen on December 19.
  Fact 0.2: The IPL 2024 auction is slated to happen in Dubai.
Sentence 1: As we do every weekend here at Polygon, we’ve rounded up a collection of our favorite deals from the worlds of gaming and entertainment, along with some of the best-selling products that have made a recent appearance on our site.
  Fact 1.0: Polygon rounds up its favorite deals every weekend.
  Fact 1.1: The rounded-up deals come from the worlds of gaming and entertainment.
  Fact 1.2: The roundup includes some of the best-selling products that recently appeared on Polygon's site.

Retrieved items:
<item 1>
Best Golf Betting Sites and Apps - Top Sportsbooks for Golf 2023 (Sporting News, 2023-10-13T21:38:36+00:00)
2024 PGA Tour schedule

The PGA Tour will revert back to a calendar-year schedule for the first time since 2012. The 2024 PGA Tour schedule is comprised of 36 events starting in
January. There are eight "signature events" which are highlighted in bold. The 2024 FedEx Cup Champion will receive $25 million.

Jan. 4-7 The Sentry

Jan. 11-14 Sony Open in Hawaii

Jan. 18-21 The American Express

Jan. 24-27 Farmers Insurance Open

Feb. 1-4 AT+T Pebble Beach Pro-Am

Feb. 8-11 WM Phoenix Open

Feb. 15-18 Genesis Invitational

Feb. 22-25 Mexico Open

Feb.
</item 1>

<item 2>
IPL 2024 Auction Live: Starc, Cummins in spotlight as Dubai set for ‘richie-rich’ carnival (Insidesport, 2023-12-18T23:30:00+00:00)
2:12PM IST: Pat Cummins becomes most expensive player of IPL. SRH bag Australia captain for Rs 20.50 Cr

2:05 PM IST: Pat Cummins is up next and it’s a bidding war between CSK and MI. RCB have joine dthe race at 5 Cr. SRH have joined at 8 Cr.

2:00 PM IST: Azmatullah Omarzai goes to GT for Rs 50 lakh.

2:00 PM IST: SRH and CSK are in a bidding war for Shardul Thakur. With SRH pulling out, CSK have their all-rounder for Rs 4Cr. It’s a homecoming for Shardul.

2:00 PM IST: Shardul Thakur is up next and CSK have jumped in.

1:55 PM IST: CSK, DC and PBKS are in a bidding war for Rachin Ravindra.
</item 2>

<item 3>
Is the Coverage on Taylor Swift and Travis Kelce’s Romance Nothing but Hype or a Pivotal Shift in NFL’s Century-Old Game Plan Towards Global Recognition?
(Essentially Sports, 2023-10-25T21:30:41+00:00)
Billionaire entrepreneur Mark Cuban, who paid $1.8 million (approx.) in penalties on behalf of his team, the Dallas Mavericks, fondly remembered the former NBA
commissioner David Stern, on his death in January 2020. Stern came and instituted an anti-drug agreement and even banned All-Star player Michal Richardson for
life for drug abuse. The revitalized image of the NBA helped rake in the moolah from sponsors and made it more appealing to fans. He even went against the tide
to open up the Olympic basketball competition to NBA players resulting in the famous “Dream Team” of 1992. America has never failed to win a medal in the 19
Olympic basketball games that it has played since then.

ADVERTISEMENT Article continues below this ad

The NFL has had its fair share of, um, let’s say, “bumps” down the road as well.
</item 3>

<item 4>
MLB Winter Meetings tracker: Live updates on news, rumors, signings and trades for 2023 free agency (Sporting News, 2023-12-03T23:24:00+00:00)
Who will hand him that contract has been much more of a mystery. Little has been leaked about the top suitors for Ohtani beyond the usual suspects. Passan
reported that at least three teams initially believed to be in the running — the Mets, Rangers and Red Sox — are believed to be out now. The teams most likely
to still be in the mix are the Dodgers, Cubs, Blue Jays and Angels, with the Giants' status in the race for Ohtani unknown.

Star players could be traded

Date: Friday, Dec. 1

Source: Jeff Passan, ESPN

The free agency pool outside of Ohtani, Cody Bellinger, Blake Snell and Yoshinobu Yamamoto is a bit lacking in star power, but the trade market could ensure
several big-name players are on the move this offseason.
</item 4>

<item 5>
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
</item 5>

<item 6>
IPL 2024 Auction Live: Starc, Cummins in spotlight as Dubai set for ‘richie-rich’ carnival (Insidesport, 2023-12-18T23:30:00+00:00)
CSK: Akash Singh, Ambati Rayudu, Ben Stokes, Bhagath Varma, Dwaine Pretorius, Kyle Jamieson, Sisanda Magala, Subhranshu Senapati.

10.40 AM: There will be a lot of teams that will be eyeing the English players, but then they won’t be available for the playoffs. This could go against them in
bagging a big contract.

10.10 AM: Kaushal Tambe (Maharashtra) and Sahil Dhiwan (Rajasthan) have been added to the list of players to go under the hammer. South African Nandre Burger
moved to capped players list.

9.43 AM: Here are some things to know. Out of the 77 players that can be bought, only 30 are reserved for overseas players. Also, the opening of the trade
window could see some surprising moves.
</item 6>

<item 7>
IPL 2024 Auction Live: Starc, Cummins in spotlight as Dubai set for ‘richie-rich’ carnival (Insidesport, 2023-12-18T23:30:00+00:00)
With CSK pulling out, LSG have joined in at 4 Cr.

3:15 PM IST: Chetan Sakariya is up next and KKR are the only bidder at Rs 50L

3:15 PM IST: Lockie Ferguson goes unsold

3:13 PM IST: Kusal Mendis also goes unsold.

3:12 PM IST: Australian Josh Inglis is next at base price of Rs 2 Cr and he remains unsold.

3:10 PM IST: KS Bharat is up next and he goes to KKR for Rs 50 L

3:08 PM IST: Tristan Stubbs goes to Delhi Capitals for Rs 50 L

3:08 PM IST: Phil Salt goes unsold

K.S.
</item 7>

<item 8>
IPL 2024 Auction Live: Starc, Cummins in spotlight as Dubai set for ‘richie-rich’ carnival (Insidesport, 2023-12-18T23:30:00+00:00)
9:05 PM IST: It’s a wrap. A total of Rs 230.45 Cr have been spent for 72 players combined.

9:00 PM IST: Sourabh Chauhan to RCB for Rs 20 L

9:00 PM IST: South African Nandre Burger goes to RR for Rs 50 L

8:59 PM IST: Avinash Rao Aravely to CSK for 20 L

8:54 PM IST: Abid Mushtaq to RR for 20 L.

8:54 PM IST: Swastik Chikara goes to DC and with that Rishabh Pant & Co complete the squad.

8:51 PM IST: English bowler Gus Atkinson goes to KKR for Rs 1 Cr.

8:50 PM IST: Mohammad Nabi has a new home at Mumbai Indians for Rs 1.5 Cr.
</item 8>

<item 9>
IPL 2024 Auction Live: Starc, Cummins in spotlight as Dubai set for ‘richie-rich’ carnival (Insidesport, 2023-12-18T23:30:00+00:00)
8:11 PM IST: Jathavedh Subramaniam to SRH for Rs 20 L

8:10 PM IST: Punjab Kings pick Prince Choudhary for Rs 20 L

8:00 PM IST: Bidding war for Robin Minz between MI and CSK. SRH have joined the race at Rs 3 Cr. But it’s Gujarat Titans who win the race at Rs 3.6 Cr.

7:55 PM IST: Ashutosh Sharma to PBKS for Rs 20 L

7:53 PM IST: Sumit Kumar is up and it’s a bidding contest between DC & KKR. DC win the race for Sumit at Rs 1 Cr.
</item 9>

<item 10>
N.F.L. Executives on the Biggest Questions Facing Super Bowl Contenders (The New York Times, 2023-10-16T23:58:53+00:00)
Randy Mueller raised the thought last week, recalling examples from his career as a GM when offering a pick one round higher than a prospect’s actual draft
round proved alluring. Detroit used a third-round choice for Hooker, who is recovering from ACL surgery. Hooker would have been valued higher if healthy. Could
that be true again at some point in the future?

• News that Indianapolis Colts rookie quarterback Anthony Richardson might undergo season-ending shoulder surgery could carry a silver lining. Richardson got to
play enough for the Colts to evaluate where he stands, but if he shuts it down for the season, neither he nor the team would have to suffer through a full
season of growing pains. Gardner Minshew’s three-pick game against Jacksonville on Sunday works against the idea Indy is better positioned to compete with the
journeyman in the lineup, but most coaches and execs I’ve spoken with believe that to be the case in the short term.
</item 10>

<item 11>
NFL Best Bets Week 9: Colts clobber Panthers, Dolphins drop Chiefs in Germany (Sporting News, 2023-11-03T20:56:00+00:00)
The past few weeks of the 2023 NFL season have reminded us that no matter how smooth you sail to start the voyage, choppy waters will surely come at some point.
We started the first six weeks with a best bets winning percentage of well over .700, but we have come crashing back down to Earth over the past two weeks. We
love our Week 9 best bets, though, and we're confident that we can all get back on track and make you some cash.

Every Friday afternoon, we unveil my favorite moneyline, spread, over/under, and player prop wagers for the upcoming weekend. We run the gauntlet and handpick
the best value opportunities on Caesars and SuperDraft, then tell you exactly how and why you should attack the books to make some money. And through eight
weeks, despite some bumps in the road, we have made plenty of money.
</item 11>

<item 12>
IPL 2024 Auction Live: Starc, Cummins in spotlight as Dubai set for ‘richie-rich’ carnival (Insidesport, 2023-12-18T23:30:00+00:00)
6:19 PM IST: Kartik Tyagi is up and GT, KKR & LSG are in a three-way bidding war. GT win the race at Rs 60 L.

6:19 PM IST: Akash Singh goes to SRH for Rs 20 L

6:17 PM IST: Gujarat Titans bag Suashant Mishra for Rs 2.20 Cr

6:15 PM IST: Sushant Mishra is up next and it’s a bidding war between MI and GT.

6:11 PM IST: Yash Dayal has breached the 4 Cr mark. It’s RCB who have got Yash Dayal for Rs 5 Cr.

6:11 PM IST: Uncapped fast bowlers are up and the auction begins with Yash Dayal.

6:07 PM IST: The price has already breached Rs 7 Cr for Kumar Kushagra. And DC have won the bidding war at Rs 7.2 Cr.
</item 12>

<item 13>
IPL 2024 Auction Live: Starc, Cummins in spotlight as Dubai set for ‘richie-rich’ carnival (Insidesport, 2023-12-18T23:30:00+00:00)
The Kiwi all-rounder has breached 1 Cr mark.

1:55 PM IST: Rachin Ravindra is up next and CSK are the opening bidder.

1:52 PM IST: Sunrisers Hyderabad have bid at the base price and with no interest in the player, Wanindu Hasaranga to play for a new franchise.

1:50 PM IST: Wanindu Hasaranga is the first up in Set 2. He has a base price of Rs 1.5 Cr.

1:50 PM IST: First set of all-rounders is up next

1:42 PM IST: Anil Kumble:

RR don’t need any bowlers and they needed an overseas batter who can finish games to complement Hetmyer. They wanted some solidity and Powell gives RR the
batting hold in the side.

1:41 PM IST: Only three batters are sold from the first round and they are: Travis Head, Rovman Powell and Harry Brook.
</item 13>

<item 14>
IPL 2024 Auction Live: Starc, Cummins in spotlight as Dubai set for ‘richie-rich’ carnival (Insidesport, 2023-12-18T23:30:00+00:00)
That should be their thought process. They got to be smart”

12:50 PM IST: RCB will focus on bowlers: AB de Villiers

“RCB will focus on the bowlers because it is difficult to defend at the Chinnaswamy Stadium. I am very excited with the Cameron Green but I am sure the major
focus will be on the bowlers.”

12:45 PM IST: LSG ‘think tank’ ready for IPL 2024 Auction!
</item 14>

<item 15>
Inter Miami friendly matches for 2024 preseason: Lionel Messi to play Newell's Old Boys, China tour cancelled (Sporting News, 2023-11-30T21:41:00+00:00)
With the 2023 MLS season closing earlier than expected for Inter Miami, eliminated from playoff contention, Lionel Messi will have significant time off before
the new campaign begins in February 2024.

With every new season come preseason friendlies, as the players hope to ramp up their match fitness prior to the start of the coming campaign. Players need game
time to build their bodies to the point where they can play full 90-minute matches, especially when they are contesting multiple games a week.

Inter Miami's preseason will be watched with extra observation as Messi draws considerable attention wherever he goes, home or abroad. The Argentina star had
looked like being part of a tour of China, although that's no longer the case, while the prospect of facing a familiar side from home is a tantalising one.

The Sporting News has compiled all the known preseason matches either confirmed or reported prior to the start of Inter Miami's 2024 season.
</item 15>

<item 16>
IPL 2024 Auction Live: Starc, Cummins in spotlight as Dubai set for ‘richie-rich’ carnival (Insidesport, 2023-12-18T23:30:00+00:00)
12:45 PM IST: LSG ‘think tank’ ready for IPL 2024 Auction!

𝙆𝙤𝙞 𝙥𝙤𝙤𝙘𝙝𝙚 𝙩𝙤𝙝 𝙗𝙖𝙩𝙖𝙣𝙖 𝙠𝙚 𝙝𝙪𝙢 𝙖𝙖𝙮𝙚𝙞𝙣 𝙝𝙖𝙞 😎 pic.twitter.com/6c8ghc5bT6 — Lucknow Super Giants (@LucknowIPL) December 19, 2023

12:40 PM IST: After homecoming at KKR, mentor Gautam Gambhir has arrived at the auction centre.
</item 16>

<item 17>
IPL 2024 Auction Live: Starc, Cummins in spotlight as Dubai set for ‘richie-rich’ carnival (Insidesport, 2023-12-18T23:30:00+00:00)
5:34 PM IST: Shahrukh Khan is up next and it’s a bidding war between GT & PBKS. It’s still between the two but the price has crossed 6Cr

5:34 PM IST: Arshin Kulkarni goes to LSG for Rs 20 L

05:30 PM IST: Sarfaraz Khan is up next and he goes unsold.

05:28 PM IST: KKR pick Angkrish Raghuvanshi for base price of Rs 20 L

05:26 PM IST: Delhi join the race for Sameer Rizvi and the price is up at Rs 8 Cr. Finally, CSK have Sameer at 8.4 Cr.

05:24 PM IST: It’s still between CSK and GT and the Sameer Rizvi has breached 6 Crore mark already. He was outstanding in UP T20 League.
</item 17>

<item 18>
IPL 2024 Auction Live: Starc, Cummins in spotlight as Dubai set for ‘richie-rich’ carnival (Insidesport, 2023-12-18T23:30:00+00:00)
₹31.4 crore. Mumbai Indians (MI): ₹17.25 crore.

₹17.25 crore. Gujarat Titans (GT): ₹38.15 crore

₹38.15 crore Lucknow Super Giants (LSG): ₹13.15 crore

₹13.15 crore Kolkata Knight Riders (KKR): ₹32.7 crore

₹32.7 crore Rajasthan Royals (RR): ₹14.5 crore

₹14.5 crore Delhi Capitals (DC): ₹28.9 crore

₹28.9 crore Punjab Kings (PBKS): ₹29.1 crore

₹29.1 crore Sunrisers Hyderabad (SRH): ₹34 crore

We will bring you live updates for the IPL 2024 Auction. From bidding war updates to social media reactions, we have got you covered. Do join us at 8:00 AM IST
for the biggest cricketing day of the year.
</item 18>

<item 19>
IPL 2024 Auction Live: Starc, Cummins in spotlight as Dubai set for ‘richie-rich’ carnival (Insidesport, 2023-12-18T23:30:00+00:00)
Also, the opening of the trade window could see some surprising moves.

9.20 AM: In great news for Delhi Capitals fans, Rishabh Pant will be part of the auction, and will make a comeback for next year’s IPL.

8.49 AM: In today’s auction, all eyes will be on Mitchell Starc, who could be back in the IPL fold after 2015. He could just be the biggest buy this time
around.

8.31 AM: Hello and welcome to our coverage of IPL 2024 Auctions. Who will attract the highest bid, who will go unsold? Find all the answers here at InsideSport.

The D-day is here! The Indian Premier League (IPL) 2024 auction is set to take place at Coca-Cola arena in Dubai on Tuesday. A total of 333 players will go
under the hammer. There are only 77 slots available including 30 overseas slots.

Auction Briefing ✅
</item 19>

<item 20>
IPL 2024 Auction Live: Starc, Cummins in spotlight as Dubai set for ‘richie-rich’ carnival (Insidesport, 2023-12-18T23:30:00+00:00)
7:10 PM IST: The last accelarated round is set to begin soon. And it will be the last round of IPL 2024 Auction.

6:33 PM IST: Shreyas Gopal goes to MI for Rs 20 L

6:28 PM IST: Murugan Ashwin goes unsold

6:28 PM IST: M Siddharth is up next and there is a bidding war between RCB & LSG. RCB have pulled out and it’s LSG who bag Siddharth for 2.4 Cr.

6:25 PM IST: Manav Suthar to GT for 20 L.

6:25 PM IST: A lucky fan Karan Bahrat Tanna will help the auctioneer Mallika Sagar through the uncapped spinner category.

6:24 PM IST: Rasikh Dar goes to DC for Rs 20 L

6:21 PM IST: Ishan Porel is up next and he goes unsold.
</item 20>

<item 21>
Top 25 MLB offseason trade candidates (Yardbarker, 2023-11-13T23:16:32+00:00)
While the offseason has gotten rolling, trade season hasn’t quite arrived. The Tigers acquired Mark Canha from Milwaukee in the biggest swap of the first couple
weeks. Otherwise, the GM Meetings simply served to set the stage for future transactions.

That’ll surely involve some notable trades. Unlike the summer deadline, projecting which players will change hands is difficult at this stage of the offseason.

Aside from the A’s, there aren’t any teams clearly in rebuild mode. Clubs like the Rockies, Royals, White Sox, Nationals and Angels have uphill paths to
contention, yet none has indicated they’re prepared to punt on the 2024 season entirely.

The Padres, Twins, Rays, Brewers and Guardians are all aiming to contend but have questions about their payroll. That’s standard operating procedure for Tampa
Bay, Milwaukee and Cleveland. San Diego and, to a lesser extent, Minnesota have shown a willingness to spend in recent years but are scaling back — in both
cases, likely tied to their uncertain local television rights contracts.
</item 21>

<item 22>
IPL 2024 Auction Live: Starc, Cummins in spotlight as Dubai set for ‘richie-rich’ carnival (Insidesport, 2023-12-18T23:30:00+00:00)
3:35 PM IST: KKR & GT have joined the race at 13 Cr. DC and MI are out of the race. RCB are awfully silent.

3:32 PM IST: It’s Rishabh Pant who is leading the bid for DC and he wants Mitchell Starc at any cost. Not so long ago, he was up against Starc in Australia,
facing his fiery deliveries.

3:28 PM IST: Mitchell Starc is up next. It’s a all-out bidding war between MI and DC.

3:28 PM IST: LSG win the bidding war for Shivam Mavi at Rs 6.4 Cr.

3:28 PM IST: Shivam Mavi is up next and it’s a battle between RCB and LSG. He has breached 6 Cr mark.

3:21 PM IST: Gujarat Titans finally have Umesh Yadav for Rs 5.8 Cr.
</item 22>

<item 23>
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
Inter Miami friendly matches for 2024 preseason: Lionel Messi to play Newell's Old Boys, China tour cancelled (Sporting News, 2023-11-30T21:41:00+00:00)
MORE: Read all the details regarding Inter Miami vs Al Nassr featuring Messi vs Ronaldo

Inter Miami friendly matches for 2024 preseason

Below are all the known fixtures that have either been confirmed by the club directly or widely reported by media.

It was anticipated that Inter Miami would embark on a two-match tour of China, but that has now been cancelled, with the trip proving too difficult logistically
to arrange. It was replaced by a friendly against fellow MLS side NYCFC to honor Lionel Messi's Ballon d'Or.

The biggest confirmed match is the meeting between Messi and rival Cristiano Ronaldo as Inter Miami announced a pair of fixtures in Saudi Arabia, including
against Ronaldo's Al Nassr on February 1.

MORE: When does Inter Miami's 2024 season begin? Lionel Messi to retake field in February

Confirmed Inter Miami preseason fixtures

Unconfirmed Inter Miami preseason fixtures reported

Date Kickoff (ET) Match Location Sat, Jan.
</item 25>

<item 26>
N.F.L. Executives on the Biggest Questions Facing Super Bowl Contenders (The New York Times, 2023-10-16T23:58:53+00:00)
GO DEEPER Behind the AI magic that lets Amazon's Prime Vision show the NFL like never before

• Buffalo Bills: Are the defensive injuries too much to overcome?

What I think: The rest of the conference is the key variable. The Bills are diminished. They have imperfections. But Buffalo already defeated the Dolphins. The
other AFC teams aren’t exactly peaking. Kansas City and Cincinnati appear easier to defend this season than in the recent past. We’ll see how well the Dolphins
hold up. This can still be Buffalo’s season.

Exec comment: “Matt Milano and Tre’Davious White, those are huge injuries for that football team. The Bills are not as dominant as they felt going into it with
so many injuries on defense. But the division they are in, they will still be able to slug it out and get to where they need to go. Nobody has really emerged in
the AFC to unseat these teams at the top.”
</item 26>

<item 27>
IPL 2024 Auction Live: Starc, Cummins in spotlight as Dubai set for ‘richie-rich’ carnival (Insidesport, 2023-12-18T23:30:00+00:00)
Bharat to KKR for Rs 50 L

Josh Inglis: Unsold

Kusal Mendis: Unsold

Philip Salt: Unsold

Tristan Stubbs to DC for 50 L

2:43 PM IST: It is now time for a short break. We will be back very soon.

𝑻𝒉𝒊𝒔 𝒍𝒊𝒕𝒕𝒍𝒆 PAT 𝒐𝒇 𝒍𝒊𝒇𝒆 𝒊𝒔 𝒄𝒂𝒍𝒍𝒆𝒅 𝑯𝒂𝒑𝒑𝒊𝒏𝒆𝒔𝒔 🧡



Welcome, Cummins!
</item 27>

<item 28>
Shohei Ohtani rumors tracker: Latest news, updates on free agent's MLB future (Sporting News, 2023-11-27T21:20:11+00:00)
Interesting, certainly.

Mariners out of the Ohtani chase?

Date: Nov. 17

Source: Daniel Kramer, MLB.com

Here’s the key piece of the article: “Industry sources told MLB.com this week that landing Ohtani doesn’t appear to be within the Mariners’ realistic agenda
this offseason.”

In a way, that’s surprising. The Mariners seem to check a lot of boxes for Ohtani. They’re set up to win for a long time with a bunch of young starting pitchers
and a co-superstar in Julio Rodriguez. Plus, Ohtani would get to be part of the quest for the franchise’s first World Series title, he’d get to wear the same
uniform as his baseball hero, Ichiro, and he’s lived there in the offseason. So it must be about the money, and Seattle’s reluctance to even get in the
conversation. That’s gotta be super disappointing for Mariners fans starved for a title, right?
</item 28>

<item 29>
IPL 2024 Auction Live: Starc, Cummins in spotlight as Dubai set for ‘richie-rich’ carnival (Insidesport, 2023-12-18T23:30:00+00:00)
There are only 77 slots available including 30 overseas slots.

Auction Briefing ✅



The 🔟 teams are set for tomorrow!



Are YOU ready for #IPLAuction ❓ pic.twitter.com/uCDuC30Kzn — IndianPremierLeague (@IPL) December 18, 2023

Stars like Mitchell Starc, Pat Cummins, Travis Head and Rachin Ravindra will be in the spotlight as franchises will look to fill their gaping hole for the
upcoming edition of the cash-rich league.

IPL 2024 Auction Details:

Date – December 19, Tuesday

Venue – Coca-Cola Arena, Dubai

Time (IST) – 1: 00 PM IST

Total slots – 77

Overseas slots – 30

IPL Auction Remaining Purse

Royal Challengers Bangalore (RCB): ₹23.25 crore

₹23.25 crore Chennai Super Kings (CSK): ₹31.4 crore.
</item 29>

<item 30>
Inter Miami friendly matches for 2024 preseason: Lionel Messi to play Newell's Old Boys, China tour cancelled (Sporting News, 2023-11-30T21:41:00+00:00)
The trip will see Inter Miami play a collection of top players from the Hong Kong First Division. The match will be played on February 4 at Hong Kong Stadium,
which seats approximately 40,000 fans, while the club will hold an open training session the day prior. Tickets go on sale December 15 on ticket exchange site
Klook.

While the match is the only one in Asia confirmed as of yet, Inter Miami's reference of the trip as a "tour of Asia" suggests more matches could be announced in
due time. It's notable that Inter Miami will indeed travel to Asia after their attempts to play matches in China back in November fell through.

"We're very excited to be visiting Hong Kong and indeed Asia for the very first time," explained Jorge Mas, Inter Miami CF Managing Owner. "From the very
beginning we set out to be a global club at Inter Miami.
</item 30>

<item 31>
IPL 2024 Auction Live: Starc, Cummins in spotlight as Dubai set for ‘richie-rich’ carnival (Insidesport, 2023-12-18T23:30:00+00:00)
3:21 PM IST: Delhi have joined the race for Umesh Yadav at 5.2 Cr.

3:21 PM IST: Umesh Yadav is up next and it’s a bidding war between SRH and GT. He has already breached 4 Cr mark.

Patty Cummins. You beauty. You deserve every Penny put out there Champ. Win the Big ones you get International Respect. Take a Bow. 🍾🍾🍾 #iplauction2024 #IPL —
Ravi Shastri (@RaviShastriOfc) December 19, 2023

3:21 PM IST: RCB have their man Alzarri Joseph for 11.50 Cr.

3:18 PM IST: RCB have joined the race to breach 10 Cr mark for Alzarri Joseph.

3:17 PM IST: Alzarri Joseph is up next and DC & CSK are in a bidding war.
</item 31>

<item 32>
IPL 2024 Auction Live: Starc, Cummins in spotlight as Dubai set for ‘richie-rich’ carnival (Insidesport, 2023-12-18T23:30:00+00:00)
He was outstanding in UP T20 League.

05:20 PM IST: Right handed Suresh Raina Sameer Rizvi is up and it’s a bidding war between CSK and GT.

05:20 PM IST: Manan Vohra, Sourav Chauhan and Priyansh Arya go unsold.

05:17 PM IST: Time for the uncapped players. Subham Dubey joins Rajasthan Royals for 5.8 crore after intense bidding war between DC and RR.

05:07 PM IST: And we are back after an hour break. We are ready for the second phase of the auction.

04:00 PM IST: The capped players are done and now it is time for a break.

3:56 PM IST: Adil Rashid is up next. And he remains unsold.

3:55 PM IST: Spinners set is up next.
</item 32>

<item 33>
Shohei Ohtani rumors tracker: Latest news, updates on free agent's MLB future (Sporting News, 2023-11-27T21:20:11+00:00)
20

Source: Ken Rosenthal, The Athletic

Buried at the bottom of Rosenthal’s piece on what an Ohtani contract might look like — incentives, opt-outs and all sorts of stuff — is this little bit of
reporting:

An agreement at the winter meetings in Nashville the first week of December would be the ideal outcome for MLB, but not necessarily for Ohtani. He perhaps will
be better off waiting for the signing of Japanese righty Yoshinobu Yamamoto, who is expected to be posted for free agency as soon as Monday, triggering a 45-day
window for teams to negotiate with him. Losing out on the 25-year-old Yamamoto, who could command more than $200 million, might put certain teams on tilt,
improving the landscape for Ohtani.

Interesting, certainly.

Mariners out of the Ohtani chase?

Date: Nov.
</item 33>

<item 34>
Is the Coverage on Taylor Swift and Travis Kelce’s Romance Nothing but Hype or a Pivotal Shift in NFL’s Century-Old Game Plan Towards Global Recognition?
(Essentially Sports, 2023-10-25T21:30:41+00:00)
And all the effort is showing.

According to Joe Pompliano, “The NFL will bring in $20 billion in revenue this year, more than the Premier League, La Liga, Bundesliga, Serie A, and Ligue 1
combined.” Coming to the strategy part, a curious mind would perhaps think can they take a leaf out of the NBA’s playbook and reinvigorate its appeal as it aims
to conquer international audiences?

Can the NFL take a leaf out of the NBA’s grisly past and glorious recovery?

The NFL is already the world’s richest league. Calling it an incredible feat would be a gross understatement. Consider this: the English Premier League, which
is broadcast in over 212 territories, has a revenue of just $6 billion, while football games are primarily viewed in America only. However, the NFL does not
just want to stop at $18 billion.
</item 34>

<item 35>
IPL 2024 Auction Live: Starc, Cummins in spotlight as Dubai set for ‘richie-rich’ carnival (Insidesport, 2023-12-18T23:30:00+00:00)
DC win the race for Sumit at Rs 1 Cr.

7:51 PM IST: MI have also picked Anshul Kamboj for Rs 20 L

7:47 PM IST: Mumbai Indians pick Naman Dhir for Rs 20 L

7:44 PM IST: MI win the race for Nuwan Thushara at Rs 4.80 Cr

7:41 PM IST: KKR & RCB are now locked in for Nuwan Thushara. MI have joined the race as well.

7:38 PM IST: RCB & DC are locked in a bidding war for Jhye Richardson. Delhi Capitals win race for Rs 5 Cr.

7:38 PM IST: CSK bag Mustafizur Rahman for Rs 2 Cr.

7:30 PM IST: It’s now GT vs DC for Spencer Johnson and the bid has crossed 10 Cr mark. Gujarat Titans pay 10 Cr for the pacer.
</item 35>

<item 36>
IPL 2024 Auction Live: Starc, Cummins in spotlight as Dubai set for ‘richie-rich’ carnival (Insidesport, 2023-12-18T23:30:00+00:00)
It’s because of the fans that IPL is now the second most popular league in the world.

1:00 PM IST: We are just moments away from the start of the 17th IPL auction.

Decked up and HOW 😍



Setups and Arena looking stellar 🤌



Slowly building up to the #IPLAuction here in Dubai ⏳ pic.twitter.com/J0rppK0Mjq — IndianPremierLeague (@IPL) December 19, 2023

12:53 PM IST: KL is comfortable with the squad he has: LSG coach Justin Langer

“Everyone around the cricket world is watching today. Everyone is excited to see who the big earners are. KL Rahul is a calm captain and he is comfortable with
the squad he has.”

12:51 PM IST: LSG got to be smart: Zaheer Khan

“LSG will be looking at the smart buys. That should be their thought process.
</item 36>

<item 37>
Shohei Ohtani rumors tracker: Latest news, updates on Dodgers, Cubs & more as free agency short list emerges (Sporting News, 2023-12-01T22:05:46+00:00)
All eyes since the start of the offseason have been on Shohei Ohtani. And for the most part, there hasn't been much to see.

The two-way phenom is the most sought-after free agent in MLB history, with his combination of talent and marketability making him a franchise-changing player.

And the bidding for Ohtani could be winding down soon. Multiple reports have indicated Ohtani could sign at some point during the winter meetings, which are
scheduled to take place from Dec. 3 through Dec. 6.

Many of the top teams are expected to be in the mix for Ohtani. The Dodgers and Cubs are among the top teams expected to be aiming to sign the two-time AL MVP,
and plenty of others should continue to compete through the end to land him.

Here's the latest on Ohtani's free agency pursuits.
</item 37>

<item 38>
IPL 2024 Auction Live: Starc, Cummins in spotlight as Dubai set for ‘richie-rich’ carnival (Insidesport, 2023-12-18T23:30:00+00:00)
And DC have won the bidding war at Rs 7.2 Cr.

6:07 PM IST: CSK and GT are engaged in a bidding war for Kumar Kushagra. DC have joined in the race.

6:05 PM IST: Delhi Capitals have picked up a backup wicketkeeper Ricky Bhui for Rs 20 L

6:00 PM IST: England’s Tom Kohler-Cadmore goes to RR for Rs 40 L.

6:00 PM IST: Back after the break and it’s uncapped wicketkeepers’ set.

5:45 PM IST: Ramandeep Singh goes to KKR at base price of Rs 20 L

5:41 PM IST: Shahrukh Khan has once again bagged big bucks but he has a new home in Gujarat Titans for 7.4Cr.

5:41 PM IST: And Punjab Kings have pulled out of the race at 6.2 Cr.
</item 38>

<item 39>
IPL 2024 Auction Live: Starc, Cummins in spotlight as Dubai set for ‘richie-rich’ carnival (Insidesport, 2023-12-18T23:30:00+00:00)
Gujarat Titans pay 10 Cr for the pacer.

7:25 PM IST: Spencer Johnson is up and there is a bidding war for him between KKR and GT. Delhi Capitals have jumped in and it’s a three-way race now.

7:25 PM IST: David Willey has found a new home in Lucknow as the former RCB pacer gets picked for Rs 2 Cr.

7:23 PM IST: Odean Smith is up next and he goes unsold.

7:21 PM IST: Tom Curran is up next and RCB are the sole bidder at Rs 1.5 Cr.

7:20 PM IST: Rassie van der Dussen goes unsold

7:20 PM IST: Ashton Turner to LSG for Rs 1 Cr

7:16 PM IST: KKR pick up Sherfane Rutherford for Rs 1.5 Cr.

7:16 PM IST: Finn Allen is up next in the accelarated round.
</item 39>

<item 40>
IPL 2024 Auction Live: Starc, Cummins in spotlight as Dubai set for ‘richie-rich’ carnival (Insidesport, 2023-12-18T23:30:00+00:00)
And he remains unsold.

3:55 PM IST: Spinners set is up next.

Akeal Hosein: Unsold

Mujeeb Rahman: Unsold

Adil Rashid: Unsold

Mohammad Waqar Salamkheil: Unsold

Tabraiz Shamsi: Unsold

Ish Sodhi: Unsold

3:52 PM IST: Dilshan Madushanka is up next and it’s a bidding war between LSG and MI.

3:48 PM IST: Jaydev Unadkat is up next and DC & SRH are in a bidding war. SRH win the war at 1.6 Cr.
</item 40>

<item 41>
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
</item 41>

<item 42>
IPL 2024 Auction Live: Starc, Cummins in spotlight as Dubai set for ‘richie-rich’ carnival (Insidesport, 2023-12-18T23:30:00+00:00)
Welcome, Cummins! 🫡#HereWeGOrange pic.twitter.com/qSLh5nDbLM — SunRisers Hyderabad (@SunRisers) December 19, 2023

2:43 PM IST: PBKS takes Chris Woakes for 4.2 Cr.

2:40 PM IST: CSK takes Daryl Mitchell for 14 Crore.

2:35 PM IST: CSK have joined the race at Rs 12 Cr mark.

2:25 PM IST: Daryl Mitchell is up next and DC & PBKS are involved in a bidding war. He has already breached Rs 10 Cr mark.

2:25 PM IST: Punjab Kings pick Harshal Patel for 11.75 Cr

2:19 PM IST: Harshal Patel is up next and it’s a contest between GT and PBKS. He has already breached 9 Cr mark. LSG have joined the race at 11 Cr.
</item 42>

<item 43>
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
</item 43>

<item 44>
IPL 2024 Auction Live: Starc, Cummins in spotlight as Dubai set for ‘richie-rich’ carnival (Insidesport, 2023-12-18T23:30:00+00:00)
We’ll find out in no time.

11.56 AM: Dubai’s Coca-Cola Arena

11.54 AM: Message Coming in for Sourav Ganguly

Will miss being at the auctions today but have no doubt that under the leadership of Kiran and @SGanguly99 we will build a very strong squad for @IPL – all the
best @DelhiCapitals – I know a lot of hard work has gone into today — Parth Jindal (@ParthJindal11) December 19, 2023

11.47 AM: If Aakash Chorpa is to be believed, Coetzee could get well over INR 10 cr.

11.45 AM: With only 77 slots to fill, who do you think will attract the biggest bid?

11.06 AM: Here are the released players from CSK, would they go for Rachin?
</item 44>

<item 45>
IPL 2024 Auction Live: Starc, Cummins in spotlight as Dubai set for ‘richie-rich’ carnival (Insidesport, 2023-12-18T23:30:00+00:00)
LSG have joined the race at 11 Cr.

Gerald Coetzee: To MI for Rs 5 Cr

Pat Cummins: To SRH for Rs 20.50 Cr

Wanindu Hasaranga: To SRH for 1.5 Cr

Daryl Mitchell:

Azmatullah Omarzai: To SRH for Rs 4 Cr

Harshal Patel:

Rachin Ravindra: To CSK for 1.8 Cr

Shardul Thakur: Rs 4 Cr to CSK

Chris Woakes:

2:15 PM IST: Gerald Coetzee is up next and it’s a bidding contest between CSK and MI. LSG have joined in with CSK pulling out. He has breached Rs 5 Cr mark with
MI picking up the all-rounder.

2:12PM IST: Pat Cummins becomes most expensive player of IPL.
</item 45>

<item 46>
IPL 2024 Auction Live: Starc, Cummins in spotlight as Dubai set for ‘richie-rich’ carnival (Insidesport, 2023-12-18T23:30:00+00:00)
1:22 PM: Delhi Capitals and Rajasthan Royals are in bdding war for Harry Brook. It has already breached Rs 4 Cr mark.

1:22 PM: Harry Brook is up next with a base price of Rs 2 Cr.

1:22 PM: Rilee Rossouw goes unsold

1:22 PM: Rovaman Powell goes to RR for Rs 7.4 Cr.

1:20 PM: Rovman Powell breaks Rs 7 Cr-mark with KKR and RR engaged in a bidding war.

1:15 PM: Bidding war for Rovman Powell between KKR and RR.

1:15 PM: First set is of capped batters.

1:10 PM IST: Arun Dhumal, IPL Chairman

Dubai resonates the the spirit of cricket. Welcome to the fans who are at the Coca-Cola arena for the auction. It’s because of the fans that IPL is now the
second most popular league in the world.
</item 46>

<item 47>
IPL 2024 Auction Live: Starc, Cummins in spotlight as Dubai set for ‘richie-rich’ carnival (Insidesport, 2023-12-18T23:30:00+00:00)
Will the teams target him?

12.10 PM: As per a BCCI directive, all the IPL venues can’t hold any domestic game in February, and need to hand over the stadium to teams in first week of
March.

12.07 PM: Meanwhile, the IPL 2024 window starts on March 22. An early start to the tournament might force Ranji Trophy venues to shift.

12.04 PM: Harshal was released by RCB, but in the VHT, he got 18 wickets in 10 matches and scored 183 runs too. So, he would be considered for an all-rounder
role.

12.01 PM: Will the Vijay Hazare Trophy performances have an impact on the bidding? Will Harshal Patel get a bid? Will he be trusted with bowling in the death
overs again? We’ll find out in no time.
</item 47>

<item 48>
IPL 2024 Auction Live: Starc, Cummins in spotlight as Dubai set for ‘richie-rich’ carnival (Insidesport, 2023-12-18T23:30:00+00:00)
SRH win the war at 1.6 Cr.

Lockie Ferguson: Unsold

Josh Hazlewood: Unsold

Alzarri Joseph to RCB for 11.50 Cr

Dilshan Madushanka to MI for Rs 4.6 Cr

Shivam Mavi to LSG for 6.4 Cr

Chetan Sakariya to KKR for Rs 50 L

Mitchell Starc to KKR for Rs 24.75 Cr

Jaydev Unadkat to SRH for 1.6 Cr.

Umesh Yadav to GT for Rs 5.8 Cr

3:48 PM IST: Josh Hazlewood remains unsold.

3:40 PM IST: KKR pick up Mitchell Starc for Rs 24.75 Cr.

3:35 PM IST: KKR and GT have taken Mitchell Starc beyond Rs 20 Cr mark.
</item 48>

<item 49>
MLB Winter Meetings tracker: Live updates on news, rumors, signings and trades for 2023 free agency (Sporting News, 2023-12-03T23:24:00+00:00)
Roberts said Ohtani is "clearly" the Dodgers' top priority, adding that the team is confident the two-time MVP will pitch again. Roberts wasn't able to offer a
timeline for Ohtani's decision.

Pair of pitchers could be signed after Ohtani deal

Date: Tuesday, Dec. 5

Source: Jon Morosi, MLB Network

MLB is largely in a holding pattern as it awaits news on Ohtani. MLB Network's Jon Morosi reported the Rays could wind up trading Tyler Glasnow shortly after
Ohtani signs, listing the Cubs and Reds as top contenders for the ace. He also reported Yoshinobu Yamamoto could sign following Ohtani's deal, and that the Red
Sox have him among their top priorities.

Cubs losing optimism in signing Ohtani

Date: Tuesday, Dec.
</item 49>

<item 50>
Shohei Ohtani rumors tracker: Latest news, updates on free agent's MLB future (Sporting News, 2023-11-27T21:20:11+00:00)
That’s gotta be super disappointing for Mariners fans starved for a title, right?

On the other hand, maybe the M’s know all about Ohtani’s desire to keep the rumor mill quiet, and leaking “news” like this would please Ohtani and his camp.

‘Timing could be right for a Cubs-Ohtani union’

Date: Nov. 16

Source: Jesse Rogers, ESPN

The Cubs were one of the seven finalists for Ohtani the first time around, but lack of the DH in the NL at the time made it hard for Ohtani to choose Chicago.
His primary goal was showing he could both hit and pitch at a high level for an MLB team, and trying to play the outfield instead of just DHing would have been
too much, even for Ohtani.

Now, though? The NL has the DH, and the Cubs are itching to make a sport-shaking signing. Well, another sport-shaking signing.
</item 50>
=== END ITEM id=863afe3968747ad2 ===
