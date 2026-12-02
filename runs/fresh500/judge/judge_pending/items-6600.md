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

=== ITEM id=c97f5714175a0994 ===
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
Is the Coverage on Taylor Swift and Travis Kelce’s Romance Nothing but Hype or a Pivotal Shift in NFL’s Century-Old Game Plan Towards Global Recognition?
(Essentially Sports, 2023-10-25T21:30:41+00:00)
The hardcore football fans are pretty much done with the NFL harping about Travis Kelce and Taylor Swift. Reality TV star Rachel Lindsay, a longtime NFL fan,
recently slammed the “obnoxious” coverage, highlighting the “exhausting” uptick in Swifties obsessing over football. But that’s just one example of how fans are
finding this fixation a little too disrespectful towards the sport.

America’s Favorite Video Today

From the league’s humble beginnings in 1920 to the $18 billion juggernaut that it is today, the ride has been rocky with more than just a few small bumps along
the road. But with the ambitious target that NFL Commissioner, Roger Goodell, has set for 2027, is there a new strategy in the 104-year-old league’s master plan
to dominate the world sporting scene?

Why the ‘Traylor’ saga will be the key to Roger Goodell’s $27 billion target?
</item 1>

<item 2>
MLB Winter Meetings tracker: Live updates on news, rumors, signings and trades for 2023 free agency (Sporting News, 2023-12-03T23:24:00+00:00)
Juan Soto to Yankees 'close to being finalized'

Date: Wednesday, Dec. 6

Source: Jon Morosi, MLB Network

A trade between the Yankees and Padres for Soto is reportedly "close to being finalized," with right handers Michael King and Drew Thorpe expected to highlight
the return to San Diego. MLB Network's Jon Morosi reported the package will include at least two more players, neither of which will be Alex Verdugo.

Ohtani decision expected to be made before end of weekend

Date: Wednesday, Dec. 6

Source: Jon Morosi, MLB Network

MLB free agency remains largely on hold as teams wait for Ohtani to sign, and though it had at at point been reported he could sign during the winter meetings,
there appears to be a new timeline. MLB Network's Jon Morosi reported Ohtani is expected to make his pick before the end of the upcoming weekend. The winter
meetings end on Thursday.
</item 2>

<item 3>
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
</item 3>

<item 4>
Shohei Ohtani rumors tracker: Latest news, updates on Dodgers, Cubs & more as free agency short list emerges (Sporting News, 2023-12-01T22:05:46+00:00)
8

Source: Bob Nightengale, USA Today; Ben Nicholson-Smith, Sportsnet

Ohtani had a change of plans, apparently. Hours after MLB Network's Jon Morosi reported that the two-way star was headed to Toronto for a meeting on Friday, USA
Today's Nightengale and Sportsnet's Nicholson-Smith reported that Ohtani is at his home in Southern California.

The Blue Jays are still finalists to land Ohtani but his landing spot is not official yet.

Ohtani headed to Toronto on Friday

Date: Friday, Dec. 8

Source: Jon Morosi, MLB Network

Ohtani might not have officially picked a team, but he is headed to Toronto, per MLB Network's Jon Morosi. It had been previously reported he had picked the
Blue Jays, though several reports have since denied that he has made a decision.

Report: Ohtani picks Blue Jays over Dodgers

Date: Friday, Dec. 8

Source: J.P.
</item 4>

<item 5>
Shohei Ohtani rumors tracker: Latest news, updates on free agent's MLB future (Sporting News, 2023-11-27T21:20:11+00:00)
We have been promised very little of that, though. ESPN’s Jeff Passan reported this: “If visits between Ohtani and a team are reported publicly, it will be held
against the team.”

So, yeah. Probably won’t hear a ton, but that won’t stop the speculation. And it won’t stop us from passing along what precious few nuggets that are scattered
about.

MORE: Way-too-early MLB Power Rankings for 2024

Shohei Ohtani free agent rumors and updates

Ohtani has an 'affinity' for Boston, it seems

Date: Nov. 27

Source: Jeff Passan, ESPN

Hope everyone enjoyed the Thanksgiving holiday. Us baseball writers are pleased that Ohtani didn't decide to sign while the turkey was still warm. This isn't
exactly "breaking news" because rumors have been swirling, but it's an aside from an in-the-know reporter that just might give one fan base a little too much
hope and excitement.
</item 5>

<item 6>
Top 25 MLB offseason trade candidates (Yardbarker, 2023-11-13T23:16:32+00:00)
That informs the offseason trade landscape, which is headlined by a few stars deep into their arbitration windows. Without many clear rebuilders, it’s possible
we see more swaps of big leaguers at positions of need between teams that expect to compete.

Before we get to the list, a note on methodology. This isn’t a strict ranking of players’ trade value, nor is it solely about likelihood of being moved. We’re
trying to balance both of those things, an inherently subjective exercise.

All projected salaries for arbitration-eligible players are courtesy of MLBTR contributor Matt Swartz.

1. Juan Soto, LF, Padres

Other than Shohei Ohtani’s free agency, there may be no bigger story of the offseason than Soto’s future in San Diego. He is entering his final year of club
control, projected for a $33M salary that would be the highest ever for an arbitration-eligible player.

The Padres are scaling back payroll, perhaps as much as $50M.
</item 6>

<item 7>
MLB Winter Meetings tracker: Live updates on news, rumors, signings and trades for 2023 free agency (Sporting News, 2023-12-03T23:24:00+00:00)
Rays, Mariners talking trades in winter meetings

Date: Sunday, Dec. 3

Source: Jon Morosi, MLB Network

The Mariners and Rays have been frequent trade partners in recent years, and there's a chance they could be talking shop again at the winter meetings. MLB
Network's Jon Morosi reported the teams are discussing Rays utility infielder Isaac Paredes, and potentially star left fielder Randy Arozarena, in talks to
start the winter meetings.

Jays unlikely to land both Ohtani, Soto

Date: Sunday, Dec. 3

Source: Jon Morosi, MLB Network

The Blue Jays have been among the most active names in both the Ohtani and Soto markets. And of course, those talks have had fans dreaming of a lineup that
features, Ohtani, Soto, Vladimir Guerrero Jr., Bo Bichette and George Springer.
</item 7>

<item 8>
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
</item 8>

<item 9>
N.F.L. Executives on the Biggest Questions Facing Super Bowl Contenders (The New York Times, 2023-10-16T23:58:53+00:00)
Randy Mueller raised the thought last week, recalling examples from his career as a GM when offering a pick one round higher than a prospect’s actual draft
round proved alluring. Detroit used a third-round choice for Hooker, who is recovering from ACL surgery. Hooker would have been valued higher if healthy. Could
that be true again at some point in the future?

• News that Indianapolis Colts rookie quarterback Anthony Richardson might undergo season-ending shoulder surgery could carry a silver lining. Richardson got to
play enough for the Colts to evaluate where he stands, but if he shuts it down for the season, neither he nor the team would have to suffer through a full
season of growing pains. Gardner Minshew’s three-pick game against Jacksonville on Sunday works against the idea Indy is better positioned to compete with the
journeyman in the lineup, but most coaches and execs I’ve spoken with believe that to be the case in the short term.
</item 9>

<item 10>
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
</item 10>

<item 11>
IPL 2024 Auction Live: Starc, Cummins in spotlight as Dubai set for ‘richie-rich’ carnival (Insidesport, 2023-12-18T23:30:00+00:00)
6:19 PM IST: Kartik Tyagi is up and GT, KKR & LSG are in a three-way bidding war. GT win the race at Rs 60 L.

6:19 PM IST: Akash Singh goes to SRH for Rs 20 L

6:17 PM IST: Gujarat Titans bag Suashant Mishra for Rs 2.20 Cr

6:15 PM IST: Sushant Mishra is up next and it’s a bidding war between MI and GT.

6:11 PM IST: Yash Dayal has breached the 4 Cr mark. It’s RCB who have got Yash Dayal for Rs 5 Cr.

6:11 PM IST: Uncapped fast bowlers are up and the auction begins with Yash Dayal.

6:07 PM IST: The price has already breached Rs 7 Cr for Kumar Kushagra. And DC have won the bidding war at Rs 7.2 Cr.
</item 11>

<item 12>
MLB Winter Meetings tracker: Live updates on news, rumors, signings and trades for 2023 free agency (Sporting News, 2023-12-03T23:24:00+00:00)
But MLB Network's Jon Morosi said it's unlikely the Jays will land both star players, reporting they might land one of the two, but they will not add both this
offseason.

Ohtani has already received several $500+ million offers

Date: Sunday, Dec. 3

Source: Jon Heyman, NY Post

It's no surprise the bidding for Ohtani is heating up, with the star expected to sign soon. And New York Post's Jon Heyman reported Ohtani has already received
several deals that have topped $500 million, which could mean he winds up being the first $600 million player in MLB history. He added there are believed to be
five teams in the running for Ohtani.

Decision near for Ohtani

Date: Sunday, Dec. 3

Source: Jon Morosi, MLB Network

Nothing gets the hot-stove crowd excited like a big move during the winter meetings, and the biggest move of the offseason could come this week in Nashville or
soon after.
</item 12>

<item 13>
When was the first Cricket World Cup? History, winners' list and tournament details ahead of 2023 men's ODI showpiece (Sporting News, 2023-10-01T23:10:05+00:00)
Both the host teams met in the semi-finals at Eden Gardens, Kolkata. India's poor performance sparked an unruly crowd to protest against the home team and Sri
Lanka was declared the winner by default, due to the halt in play.

Sri Lanka then went on to win the trophy that year, and they were back to try and defend it three years later in England, rather than the usual four-year cycle.

Following the 1996 event the ICC opted to try and revamp the schedule, with three years between events rather than four. But the move proved unpopular and 1999
was the only tournament to follow that pattern.

When was the last time India hosted the ODI Cricket World Cup?

The last time India welcomed the ODI Cricket World Cup was in 2011, when they were co-hosts with Sri Lanka and Bangladesh.

Pakistan were barred from hosting due to terrorist attacks on the Sri Lankan team when touring the country a couple of years prior to the World Cup.
</item 13>

<item 14>
MLB Winter Meetings tracker: Live updates on news, rumors, signings and trades for 2023 free agency (Sporting News, 2023-12-03T23:24:00+00:00)
Passan reported a trade of Soto appears to be "edging closer to becoming a reality," and while several teams are out on him because of his large salary and
pending free-agent status, there still could be a large market for the star outfielder.

Much of the rest of the names on the trade market are arms. Dylan Cease and Tyler Glasnow are the pitchers most likely to be dealt this offseason, and Cleveland
could also hold a pair of intriguing trade chips in closer Emmanuel Clase and former Cy Young winner Shane Bieber. The Brewers have also begun trade talks for
former Cy Young winner Corbin Burnes.
</item 14>

<item 15>
IPL 2024 Auction Live: Starc, Cummins in spotlight as Dubai set for ‘richie-rich’ carnival (Insidesport, 2023-12-18T23:30:00+00:00)
We’ll find out in no time.

11.56 AM: Dubai’s Coca-Cola Arena

11.54 AM: Message Coming in for Sourav Ganguly

Will miss being at the auctions today but have no doubt that under the leadership of Kiran and @SGanguly99 we will build a very strong squad for @IPL – all the
best @DelhiCapitals – I know a lot of hard work has gone into today — Parth Jindal (@ParthJindal11) December 19, 2023

11.47 AM: If Aakash Chorpa is to be believed, Coetzee could get well over INR 10 cr.

11.45 AM: With only 77 slots to fill, who do you think will attract the biggest bid?

11.06 AM: Here are the released players from CSK, would they go for Rachin?
</item 15>

<item 16>
MLB free agency tracker: Live updates on news, rumors, signings and trades after 2023 Winter Meetings (Sporting News, 2023-12-23T23:54:00+00:00)
Shohei Ohtani and Juan Soto have already found new homes, but much of the MLB offseason has yet to play out.

Japanese pitcher Yoshinobu Yamamoto is the focus of many teams as he prepares to sign a massive deal, while Blake Snell, Cody Bellinger and Jordan Montgomery
remain on the market. The trade market is also expected to be active once more dominoes fall, with Dylan Cease, Corbin Burnes and Tyler Glasnow among starters
who could be moved this winter.

The Winter Meetings are over, but because of the timeline of major decisions by Ohtani and Yamamoto, there could be a flurry of activity leading up to the end
of the year.

MORE: Why Shohei Ohtani signed with Dodgers over Blue Jays, other suitors

Sporting News is tracking the rumors, signings and trades as MLB free agency continues. Follow along below for the latest news.
</item 16>

<item 17>
IPL 2024 Auction Live: Starc, Cummins in spotlight as Dubai set for ‘richie-rich’ carnival (Insidesport, 2023-12-18T23:30:00+00:00)
12:45 PM IST: LSG ‘think tank’ ready for IPL 2024 Auction!

𝙆𝙤𝙞 𝙥𝙤𝙤𝙘𝙝𝙚 𝙩𝙤𝙝 𝙗𝙖𝙩𝙖𝙣𝙖 𝙠𝙚 𝙝𝙪𝙢 𝙖𝙖𝙮𝙚𝙞𝙣 𝙝𝙖𝙞 😎 pic.twitter.com/6c8ghc5bT6 — Lucknow Super Giants (@LucknowIPL) December 19, 2023

12:40 PM IST: After homecoming at KKR, mentor Gautam Gambhir has arrived at the auction centre.
</item 17>

<item 18>
Shohei Ohtani rumors tracker: Latest news, updates on Dodgers, Cubs & more as free agency short list emerges (Sporting News, 2023-12-01T22:05:46+00:00)
Coincidentally, Ohtani made his original decision to sign with the Angels on Dec. 8, 2017, six years to the day.

Dave Roberts says Dodgers met with Ohtani

Date: Tuesday, Dec. 5

Source: Alden Gonzalez, ESPN

Dodgers manager Dave Roberts told reporters Tuesday that the team met with Ohtani for 2-3 hours over the weekend. Roberts said Ohtani is "clearly" the Dodgers'
top priority, adding that the team is confident the two-time MVP will pitch again. Roberts wasn't able to offer a timeline for Ohtani's decision.

Cubs losing optimism in signing Ohtani

Date: Tuesday, Dec. 5

Source: Bob Nightengale, USA Today

The Cubs have been viewed as one of Ohtani's likeliest destinations for a while. It appears that might no longer be the case.
</item 18>

<item 19>
Inter Miami friendly matches for 2024 preseason: Lionel Messi to play Newell's Old Boys, China tour cancelled (Sporting News, 2023-11-30T21:41:00+00:00)
"From the very beginning we set out to be a global club at Inter Miami. This is a wonderful opportunity to do just that; we hope to enthuse and inspire new
Inter Miami fans in Hong Kong and across Asia who share our passion for fútbol."

“Hong Kong is a beautiful city with a great sports scene,” added Inter Miami CF Co-Owner, David Beckham. “Throughout my career, I have spent a lot of time in
Asia - I am so pleased to have the opportunity to bring Inter Miami to play our first international tour match in this fantastic city.”

Vissel Kobe to face Inter Miami in Tokyo

Following the match with Hong Kong, Inter Miami will head to Tokyo to take on J1 League champions Vissel Kobe.

The game will take place at the Japan National Stadium and feature a very special guest: Andres Iniesta.
</item 19>

<item 20>
Inter Miami friendly matches for 2024 preseason: Lionel Messi to play Newell's Old Boys, China tour cancelled (Sporting News, 2023-11-30T21:41:00+00:00)
With the 2023 MLS season closing earlier than expected for Inter Miami, eliminated from playoff contention, Lionel Messi will have significant time off before
the new campaign begins in February 2024.

With every new season come preseason friendlies, as the players hope to ramp up their match fitness prior to the start of the coming campaign. Players need game
time to build their bodies to the point where they can play full 90-minute matches, especially when they are contesting multiple games a week.

Inter Miami's preseason will be watched with extra observation as Messi draws considerable attention wherever he goes, home or abroad. The Argentina star had
looked like being part of a tour of China, although that's no longer the case, while the prospect of facing a familiar side from home is a tantalising one.

The Sporting News has compiled all the known preseason matches either confirmed or reported prior to the start of Inter Miami's 2024 season.
</item 20>

<item 21>
MLB Winter Meetings tracker: Live updates on news, rumors, signings and trades for 2023 free agency (Sporting News, 2023-12-03T23:24:00+00:00)
The Athletic's Ken Rosenthal reports Ohtani is "believed" to have met with the Blue Jays at the team's complex in Florida on Monday, far away from the meetings
in Nashville. The Blue Jays have been pursuing Ohtani and Juan Soto in hopes of striking a deal for one of the two stars.

Shohei Ohtani, Yoshinobu Yamamoto decision not expected until after winter meetings

Date: Monday, Dec. 4

Source: Jon Heyman, The New York Post

The baseball markets are waiting for the first major domino to fall this offseason in free agency, but it does not appear as though that will happen before the
winter meetings conclude. Jon Heyman reports that neither Shohei Ohtani not Yoshinobu Yamamoto are expected to get a deal done before the final meetings on
Wednesday.

Wade Miley back with Brewers on 1-year deal

Date: Monday, Dec.
</item 21>

<item 22>
Shohei Ohtani rumors tracker: Latest news, updates on Dodgers, Cubs & more as free agency short list emerges (Sporting News, 2023-12-01T22:05:46+00:00)
The Giants are considered to be an unknown.

In addition to the teams, Passan also reported Ohtani is expecting a contract somewhere between $550 and $600 million, which would be the largest guaranteed
contract in North American sports.

Blue Jays could alter roster with Ohtani signing

Date: Nov. 30

Source: Jon Heyman, New York Post

The Blue Jays are one of the teams believed to still be among the strongest in the mix for Ohtani. The New York Post's Jon Heyman reported there could be some
changes if Ohtani signs with the Blue Jays, however, reporting that some rivals believe Bo Bichette and Vladimir Guerrero Jr. could hit the trade block if
Toronto lands the star.

Trading the two infielders might seem counterproductive to signing Ohtani in the first place. Those two would be the biggest supporting bats in the lineup
around Ohtani.
</item 22>

<item 23>
Shohei Ohtani rumors tracker: Latest news, updates on Dodgers, Cubs & more as free agency short list emerges (Sporting News, 2023-12-01T22:05:46+00:00)
It appears that might no longer be the case. USA Today's Bob Nightengale reported one high-ranking executive believes the Cubs' optimism of signing Ohtani "has
now significantly wanted." The report stated that leaves the Dodgers, Blue Jays, Angels and Giants as the remaining finalists.

Ohtani has 'positive feeling' about Blue Jays

Date: Tuesday, Dec. 5

Source: Jon Heyman, The New York Post

The Blue Jays reported met with Ohtani on Monday, but even before he went to talk with the team, Ohtani reportedly had a "positive feeling about Toronto," along
with other cities and teams, including the Dodgers. He has been linked to Toronto and Los Angeles throughout the process.

Blue Jays 'believed' to have met with Shohei Ohtani

Date: Monday, Dec.
</item 23>

<item 24>
Shohei Ohtani rumors tracker: Latest news, updates on free agent's MLB future (Sporting News, 2023-11-27T21:20:11+00:00)
The Hot Stove dominoes have started to fall, but everyone who loves baseball — fans, players, coaches, front-office types and everyone else — is waiting for
free agent Shohei Ohtani’s decision. Where will the global superstar sign his next contract?

He’s played his entire six-year MLB career with the Angels, but his teams haven’t even sniffed the postseason and Ohtani’s made his desire to win crystal clear,
so he won’t be back. Will he chase every dollar possible, going solely by the highest offer? That seems unlikely, too. Remember, Ohtani wants to win.

Lots of teams can meet Ohtani in that middle ground, offering both lots of money — he will absolutely sign the largest contract in baseball history — and lots
of chances to compete for a World Series title (or two or three). It’s a long list.

MORE: Ranking 15 possible destinations for Shoehei Ohtani

So, the baseball world waits for news.
</item 24>

<item 25>
IPL 2024 Auction Live: Starc, Cummins in spotlight as Dubai set for ‘richie-rich’ carnival (Insidesport, 2023-12-18T23:30:00+00:00)
CSK: Akash Singh, Ambati Rayudu, Ben Stokes, Bhagath Varma, Dwaine Pretorius, Kyle Jamieson, Sisanda Magala, Subhranshu Senapati.

10.40 AM: There will be a lot of teams that will be eyeing the English players, but then they won’t be available for the playoffs. This could go against them in
bagging a big contract.

10.10 AM: Kaushal Tambe (Maharashtra) and Sahil Dhiwan (Rajasthan) have been added to the list of players to go under the hammer. South African Nandre Burger
moved to capped players list.

9.43 AM: Here are some things to know. Out of the 77 players that can be bought, only 30 are reserved for overseas players. Also, the opening of the trade
window could see some surprising moves.
</item 25>

<item 26>
IPL 2024 Auction Live: Starc, Cummins in spotlight as Dubai set for ‘richie-rich’ carnival (Insidesport, 2023-12-18T23:30:00+00:00)
Welcome, Cummins! 🫡#HereWeGOrange pic.twitter.com/qSLh5nDbLM — SunRisers Hyderabad (@SunRisers) December 19, 2023

2:43 PM IST: PBKS takes Chris Woakes for 4.2 Cr.

2:40 PM IST: CSK takes Daryl Mitchell for 14 Crore.

2:35 PM IST: CSK have joined the race at Rs 12 Cr mark.

2:25 PM IST: Daryl Mitchell is up next and DC & PBKS are involved in a bidding war. He has already breached Rs 10 Cr mark.

2:25 PM IST: Punjab Kings pick Harshal Patel for 11.75 Cr

2:19 PM IST: Harshal Patel is up next and it’s a contest between GT and PBKS. He has already breached 9 Cr mark. LSG have joined the race at 11 Cr.
</item 26>

<item 27>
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
</item 27>

<item 28>
MLB free agency tracker: Live updates on news, rumors, signings and trades after 2023 Winter Meetings (Sporting News, 2023-12-23T23:54:00+00:00)
Kansas City can use plenty of rotation help after a dismal 2023 season, so Lugo figures to be one of the Royals' top arms in 2024 and perhaps beyond.

Yamamoto to meet with Red Sox, Blue Jays

Date: Tuesday, Dec. 12

Source: Mark Feinsand, MLB.com

MLB.com's Mark Feinsand reports Japanese ace Yoshinobu Yamamoto will meet with both the Red Sox and Blue Jays in the coming days.

Yamamoto has already met with the Mets, Giants and Yankees, with the Dodgers also believed to be involved in the bidding. With both meetings still upcoming, the
report is an indication the Yamamoto sweepstakes aren't on the verge of a conclusion.

MORE: Ranking the best fits for Japanese star Yoshinobu Yamamoto

Dodgers formally announce Ohtani signing

Date: Monday, Dec.
</item 28>

<item 29>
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
</item 29>

<item 30>
Shohei Ohtani rumors tracker: Latest news, updates on Dodgers, Cubs & more as free agency short list emerges (Sporting News, 2023-12-01T22:05:46+00:00)
All eyes since the start of the offseason have been on Shohei Ohtani. And for the most part, there hasn't been much to see.

The two-way phenom is the most sought-after free agent in MLB history, with his combination of talent and marketability making him a franchise-changing player.

And the bidding for Ohtani could be winding down soon. Multiple reports have indicated Ohtani could sign at some point during the winter meetings, which are
scheduled to take place from Dec. 3 through Dec. 6.

Many of the top teams are expected to be in the mix for Ohtani. The Dodgers and Cubs are among the top teams expected to be aiming to sign the two-time AL MVP,
and plenty of others should continue to compete through the end to land him.

Here's the latest on Ohtani's free agency pursuits.
</item 30>

<item 31>
N.F.L. Executives on the Biggest Questions Facing Super Bowl Contenders (The New York Times, 2023-10-16T23:58:53+00:00)
GO DEEPER Behind the AI magic that lets Amazon's Prime Vision show the NFL like never before

• Buffalo Bills: Are the defensive injuries too much to overcome?

What I think: The rest of the conference is the key variable. The Bills are diminished. They have imperfections. But Buffalo already defeated the Dolphins. The
other AFC teams aren’t exactly peaking. Kansas City and Cincinnati appear easier to defend this season than in the recent past. We’ll see how well the Dolphins
hold up. This can still be Buffalo’s season.

Exec comment: “Matt Milano and Tre’Davious White, those are huge injuries for that football team. The Bills are not as dominant as they felt going into it with
so many injuries on defense. But the division they are in, they will still be able to slug it out and get to where they need to go. Nobody has really emerged in
the AFC to unseat these teams at the top.”
</item 31>

<item 32>
Inter Miami season tickets: Lionel Messi demand causes 2024 prices soar to most expensive in world (Sporting News, 2023-10-04T22:12:56+00:00)
Lionel Messi's arrival at Inter Miami has brought with it a craze for fans to get a glimpse of one of the sport's most talented and legendary players of all
time.

Along with that skyrocketing attention comes a leap in prices, and sadly the club seems to be passing that cost on to the supporters.

In 2024, Inter Miami will sport some of the world's most expensive tickets, rivaling the prices of Champions League giants such as Barcelona, Arsenal, and other
massive clubs around Europe, while dwarfing other MLS ticket packages.

While Fox Sports reported the club has an extensive waiting list for 2024 season tickets, the massive increase in price could push out many of the team's most
dedicated supporters who have been with the team since its inception in 2020, causing massive turnover in the fanbase.

A reminder that for most clubs, season-ticket packages include only home league matches, and while members usually get first access to purchase tickets for
knockout competitions, those all come at an additional cost.
</item 32>

<item 33>
MLB free agency tracker: Live updates on news, rumors, signings and trades after 2023 Winter Meetings (Sporting News, 2023-12-23T23:54:00+00:00)
11

Source: Fabian Ardaya, The Athletic

According to The Athletic, Ohtani will defer a whopping $680 million of his $700 million contract from the Dodgers, receiving only $2 million per year.

While it's important to note the deal will still count as $46 million annually toward the luxury tax thresholds for Los Angeles, Ohtani is still giving the
organization much more flexibility than expected over the course of the deal.

The two-time MVP will receive $68 million per year, without interest, from 2034-43, making the present-day value of the contract much less than it originally
appeared.

MORE: Complete breakdown of Shohei Ohtani's Dodgers contract, by the minute

Giants reportedly meet with Yamamoto

Date: Monday, Dec. 11

Source: Buster Olney, ESPN

ESPN's Buster Olney reports the Giants met with Japanese ace Yoshinobu Yamamoto on Sunday, Dec. 10.
</item 33>

<item 34>
N.F.L. Executives on the Biggest Questions Facing Super Bowl Contenders (The New York Times, 2023-10-16T23:58:53+00:00)
Cover 7 | Monday A daily NFL destination that provides in-depth analysis of football’s biggest stories. Each Monday, Mike Sando breaks down the six most
impactful takeaways from the week.

The San Francisco 49ers entered Week 6 riding a 15-game winning streak and looking unstoppable with a young quarterback, Brock Purdy, who was making the game
look easy. They exited with a 19-17 defeat at Cleveland, injuries to key players and, for the first time this season, a question mark or two.

Advertisement

With the previously unbeaten Philadelphia Eagles also losing ugly Sunday, this edition of the Pick Six column addresses key questions facing Super Bowl
favorites with one-third of the 18-week regular season nearly complete.

So far this season, we’ve seen the Miami Dolphins set NFL records for offense, only to lose by four touchdowns in their lone game against a true contender.
We’ve seen the Kansas City Chiefs win with defense, sometimes in spite of their offense. We’ve seen the Buffalo Bills incur devastating injuries.
</item 34>

<item 35>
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
</item 35>

<item 36>
MLB Winter Meetings tracker: Live updates on news, rumors, signings and trades for 2023 free agency (Sporting News, 2023-12-03T23:24:00+00:00)
Kelenic, 24, is the headliner of the deal as a former No. 6 overall pick in the 2018 MLB Draft and top five-ranked prospect in 2021. The 24-year-old has not
found any consistency in his MLB career thus far, hitting .206 with a .656 OPS through three tumultuous seasons. He has 32 home runs, 109 RBI and 24 stolen
bases in 974 plate appearances.

Gonzales, 31, is also a decent rotation arm with 65 wins, 665 strikeouts and a 4.14 ERA over 893.0 innings pitched in his nine-year career.

Giants emerging as possible frontrunners for Yoshinobu Yamamoto

Date: Sunday, Dec.
</item 36>

<item 37>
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
</item 37>

<item 38>
IPL 2024 Auction Live: Starc, Cummins in spotlight as Dubai set for ‘richie-rich’ carnival (Insidesport, 2023-12-18T23:30:00+00:00)
DC win the race for Sumit at Rs 1 Cr.

7:51 PM IST: MI have also picked Anshul Kamboj for Rs 20 L

7:47 PM IST: Mumbai Indians pick Naman Dhir for Rs 20 L

7:44 PM IST: MI win the race for Nuwan Thushara at Rs 4.80 Cr

7:41 PM IST: KKR & RCB are now locked in for Nuwan Thushara. MI have joined the race as well.

7:38 PM IST: RCB & DC are locked in a bidding war for Jhye Richardson. Delhi Capitals win race for Rs 5 Cr.

7:38 PM IST: CSK bag Mustafizur Rahman for Rs 2 Cr.

7:30 PM IST: It’s now GT vs DC for Spencer Johnson and the bid has crossed 10 Cr mark. Gujarat Titans pay 10 Cr for the pacer.
</item 38>

<item 39>
NFL Best Bets Week 9: Colts clobber Panthers, Dolphins drop Chiefs in Germany (Sporting News, 2023-11-03T20:56:00+00:00)
The past few weeks of the 2023 NFL season have reminded us that no matter how smooth you sail to start the voyage, choppy waters will surely come at some point.
We started the first six weeks with a best bets winning percentage of well over .700, but we have come crashing back down to Earth over the past two weeks. We
love our Week 9 best bets, though, and we're confident that we can all get back on track and make you some cash.

Every Friday afternoon, we unveil my favorite moneyline, spread, over/under, and player prop wagers for the upcoming weekend. We run the gauntlet and handpick
the best value opportunities on Caesars and SuperDraft, then tell you exactly how and why you should attack the books to make some money. And through eight
weeks, despite some bumps in the road, we have made plenty of money.
</item 39>

<item 40>
MLB Winter Meetings tracker: Live updates on news, rumors, signings and trades for 2023 free agency (Sporting News, 2023-12-03T23:24:00+00:00)
MLB's winter meetings are always a prime time for moves to happen as many of the top executives, players and agents all come together at the same spot.

Last year's winter meetings wound up being explosive. Aaron Judge, Justin Verlander, Trea Turner and Xander Bogaerts all came away with new contracts.

This year's winter meetings could wind up being similarly busy. There is a growing sense Shohei Ohtani could sign during the winter meetings, and a move of that
magnitude could kick off the next wave of moves. There's also a number of top players on the trade market, including star Padres outfielder Juan Soto.

Starting Sunday, Dec. 3, and running through Wednesday, Dec. 6, expect MLB's offseason to really kick into high gear.

WINTER MEETINGS: Shohei Ohtani rumors, Juan Soto trade destination come to forefront

Sporting News will be tracking all the latest news and rumors from the 2023 Winter Meetings.
</item 40>

<item 41>
Is the Coverage on Taylor Swift and Travis Kelce’s Romance Nothing but Hype or a Pivotal Shift in NFL’s Century-Old Game Plan Towards Global Recognition?
(Essentially Sports, 2023-10-25T21:30:41+00:00)
From Colin Kaepernick taking a knee during the national anthem to protest against racism, to domestic violence by players, to the Deflategate and Bountygate
scandals. But there have been bigger crises as well. The Union of Concerned Scientists accused the NFL of trying to intimidate scientists studying the link
between CTE and pro football. The NFL is already way past other leagues in terms of revenue, and now with the pivotal shift in its strategy, “America’s favorite
pastime” is on its way to world domination.

ADVERTISEMENT Article continues below this ad

Editorial Disclaimer: The views expressed are those of the author and do not necessarily reflect the views of EssentiallySports.

Watch This Story: Will Patrick Mahomes Eclipse Tom Brady as the NFL Goat? Travis Kelce Responds
</item 41>

<item 42>
Is the Coverage on Taylor Swift and Travis Kelce’s Romance Nothing but Hype or a Pivotal Shift in NFL’s Century-Old Game Plan Towards Global Recognition?
(Essentially Sports, 2023-10-25T21:30:41+00:00)
Revisiting the NBA caricature back in time, the New York Knicks became the first all-Black team in 1979. But their fans made their disapproval very apparent.
“It wasn’t so much New York attitudes, but fans around the league let you know how they felt about you as an opponent and as a Black man as well,” Knicks star
Earl Monroe told Newsday.

USA Today via Reuters May 15, 2021; San Antonio, Texas, USA; Phoenix Suns forward Torrey Craig (12) and San Antonio Spurs forward Keldon Johnson (3) fight for
loose ball as Suns guards Devin Booker (1) and Chris Paul (3) look on in the third quarterat AT&T Center. Mandatory Credit: Scott Wachter-USA TODAY Sports

We could list out all the scandals, fights, and controversies here, but you get the idea.
</item 42>

<item 43>
IPL 2024 Auction Live: Starc, Cummins in spotlight as Dubai set for ‘richie-rich’ carnival (Insidesport, 2023-12-18T23:30:00+00:00)
That should be their thought process. They got to be smart”

12:50 PM IST: RCB will focus on bowlers: AB de Villiers

“RCB will focus on the bowlers because it is difficult to defend at the Chinnaswamy Stadium. I am very excited with the Cameron Green but I am sure the major
focus will be on the bowlers.”

12:45 PM IST: LSG ‘think tank’ ready for IPL 2024 Auction!
</item 43>

<item 44>
Inter Miami friendly matches for 2024 preseason: Lionel Messi to play Newell's Old Boys, China tour cancelled (Sporting News, 2023-11-30T21:41:00+00:00)
MORE: A full rundown of how each game in the Messi vs Ronaldo matchup has played out

Inter Miami to play El Salvador in January

Inter Miami's first confirmed friendly of the 2024 preseason will see the club travel to San Sebastian to take on the El Salvador national team on January 19.

The match does not fall under an official FIFA international window, meaning the national team will likely not feature any players from Europe or other leagues
currently in season.

"We look forward to facing the El Salvador national team in what will be a good first test for our squad against the best players from the country,” said Chief
Soccer Officer and Sporting Director Chris Henderson.

Ticketing and broadcast details will be available at a later date.

MORE: All the details regarding Lionel Messi's Inter Miami contract and salary

Inter Miami visit Hong Kong in February tour of Asia

The club announced in early December that Inter Miami would take a tour of Asia in early February as part of their 2024 preseason slate.
</item 44>

<item 45>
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
</item 45>

<item 46>
Inter Miami vs FC Cincinnati live score, result, updates, highlights with Lionel Messi's MLS playoffs on line (Sporting News, 2023-10-07T21:30:00+00:00)
That's nice and all, but the best way to appreciate the fans would be to not price out the loyal supporters from season tickets next year. Instead, Inter Miami
has jacked 2024 membership rates to put the club amongst some of the most expensive tickets in not just MLS, but the world.

While there will certainly be folks who can afford those high-demand tickets, many of those individuals won't be the same fans who have supported the club from
its inception in 2020. This means Inter Miami have chosen to secure maximum profit at the expense of its fanbase, and a high turnover amongst the regular
in-person support from this season to next is likely.
</item 46>

<item 47>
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
</item 47>

<item 48>
Shohei Ohtani rumors tracker: Latest news, updates on Dodgers, Cubs & more as free agency short list emerges (Sporting News, 2023-12-01T22:05:46+00:00)
Those two would be the biggest supporting bats in the lineup around Ohtani. However, both are free agents after the 2025 season, and given the added payroll of
signing Ohtani, it's possible Toronto would view keeping the other two phenoms as too pricey.
</item 48>

<item 49>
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
</item 49>

<item 50>
MLB free agency tracker: Live updates on news, rumors, signings and trades after 2023 Winter Meetings (Sporting News, 2023-12-23T23:54:00+00:00)
Twins could trade Max Kepler, Jorge Polance

Date: Sunday, Dec. 17

Source: Jon Morosi, MLB Network

The Twins are coming off an AL Central title, but could be looking to deal away two of their key players form the team. Max Kepler and Jorge Polanco could both
reportedly be on the trade market, per MLB Network's Jon Morosi, though their market could hinge on the status of other infield free agents.

Kepler appeared in 130 games for the Twins, and posted an impressive .260/.332/.484 slash line with 24 homers for Minnesota. Polanco was moved to an infield
utility role with Edouard Julien and Royce Lewis emerging into regulars, but was still solid in 80 games, logging a .255/.335/.454 slash with 14 homers.

Yamamoto requests meeting with Yankees

Date: Sunday, Dec.
</item 50>

<item 51>
IPL 2024 Auction Live: Starc, Cummins in spotlight as Dubai set for ‘richie-rich’ carnival (Insidesport, 2023-12-18T23:30:00+00:00)
8:11 PM IST: Jathavedh Subramaniam to SRH for Rs 20 L

8:10 PM IST: Punjab Kings pick Prince Choudhary for Rs 20 L

8:00 PM IST: Bidding war for Robin Minz between MI and CSK. SRH have joined the race at Rs 3 Cr. But it’s Gujarat Titans who win the race at Rs 3.6 Cr.

7:55 PM IST: Ashutosh Sharma to PBKS for Rs 20 L

7:53 PM IST: Sumit Kumar is up and it’s a bidding contest between DC & KKR. DC win the race for Sumit at Rs 1 Cr.
</item 51>

<item 52>
Is the Coverage on Taylor Swift and Travis Kelce’s Romance Nothing but Hype or a Pivotal Shift in NFL’s Century-Old Game Plan Towards Global Recognition?
(Essentially Sports, 2023-10-25T21:30:41+00:00)
Billionaire entrepreneur Mark Cuban, who paid $1.8 million (approx.) in penalties on behalf of his team, the Dallas Mavericks, fondly remembered the former NBA
commissioner David Stern, on his death in January 2020. Stern came and instituted an anti-drug agreement and even banned All-Star player Michal Richardson for
life for drug abuse. The revitalized image of the NBA helped rake in the moolah from sponsors and made it more appealing to fans. He even went against the tide
to open up the Olympic basketball competition to NBA players resulting in the famous “Dream Team” of 1992. America has never failed to win a medal in the 19
Olympic basketball games that it has played since then.

ADVERTISEMENT Article continues below this ad

The NFL has had its fair share of, um, let’s say, “bumps” down the road as well.
</item 52>

<item 53>
Inter Miami friendly matches for 2024 preseason: Lionel Messi to play Newell's Old Boys, China tour cancelled (Sporting News, 2023-11-30T21:41:00+00:00)
Inter Miami play NYCFC in Noche d'Or to replace China trip

With the club's elimination from 2023 MLS playoff contention, Lionel Messi is facing nearly a full month off from competitive fixtures before he takes the field
for Argentina against Uruguay and Brazil in CONMEBOL World Cup qualifying.

Likely with the sole intent of keeping Messi fit in that time off, and the added bonus of raking in significant cash, Inter Miami scheduled a two-match tour of
China in early November after their regular season concluded.

They were expected to visit two Chinese Super League sides, starting with a match against Qingdao Hainiu on November 5, followed by a game against Chengdu
Rongcheng three days later However, it was reported on October 30 the planned tour was off. Gaston Edu of TyC Sports reported the visit had been cancelled due
to "commercial and bureaucratic" reasons.

Inter Miami no va a viajar a China.
</item 53>

<item 54>
Amidst Managerial Shake-Ups, These 5 MLB Teams Are Looking for a New Leader: Who Are the Top Candidates? (Essentially Sports, 2023-10-30T22:30:39+00:00)
With that, one has to wait and watch who serves as the best fit.

ADVERTISEMENT Article continues below this ad

With the facts broken down, it is a matter of time that the teams narrow down their best options. MLB world will welcome 2024 with high expectations. With new
management, the fans expect teams to come back with great vigor and ferocity.

Watch This Story: Every MLB Team That Has Never Won a World Series
</item 54>

<item 55>
Is the Coverage on Taylor Swift and Travis Kelce’s Romance Nothing but Hype or a Pivotal Shift in NFL’s Century-Old Game Plan Towards Global Recognition?
(Essentially Sports, 2023-10-25T21:30:41+00:00)
The October 1 matchup between the Chiefs and the Jets drew 27 million viewers. And became the most-watched Sunday TV show since the last Super Bowl! And the
last Super Bowl had an actual concert by Rihanna.

Revealed: The Dark Side Of Pat McAfee & Why Rob Gronkowski Is In The Firing Line

Kaepernick, who? Deflategate, what? In the media frenzy surrounding the two lovebirds, other issues get thrown out of the window. How can fans forget that the
NFL is also organizing games outside the American borders with a view to garnering international appeal? The NFL has scheduled 5 games abroad this season. It is
also addressing the concussion controversies. It recently added both new concussion rules and a new $100 million initiative called “Play Smart, Play Safe,” to
make the sport safer for players. And all the effort is showing.
</item 55>

<item 56>
IPL 2024 Auction Live: Starc, Cummins in spotlight as Dubai set for ‘richie-rich’ carnival (Insidesport, 2023-12-18T23:30:00+00:00)
Bharat to KKR for Rs 50 L

Josh Inglis: Unsold

Kusal Mendis: Unsold

Philip Salt: Unsold

Tristan Stubbs to DC for 50 L

2:43 PM IST: It is now time for a short break. We will be back very soon.

𝑻𝒉𝒊𝒔 𝒍𝒊𝒕𝒕𝒍𝒆 PAT 𝒐𝒇 𝒍𝒊𝒇𝒆 𝒊𝒔 𝒄𝒂𝒍𝒍𝒆𝒅 𝑯𝒂𝒑𝒑𝒊𝒏𝒆𝒔𝒔 🧡



Welcome, Cummins!
</item 56>

<item 57>
N.F.L. Executives on the Biggest Questions Facing Super Bowl Contenders (The New York Times, 2023-10-16T23:58:53+00:00)
We’ve seen the Buffalo Bills incur devastating injuries. Here we’ll address 10 teams with the shortest Super Bowl odds, running through what I think and what
NFL insiders have to say.

The full Pick Six menu this week:

• Unanswered questions for contenders

• When “playing to win” goes too far

• Championship roster, rookie kicker

• Do they make wristbands for coaches?

• Giants, Vikings and winning too soon

• Two-minute drill: Wackiest win in a while

GO DEEPER The Eagles' 'tush push' play is taking over the NFL. But is it working?

1. Where do the top 10 current Super Bowl contenders stand one-third of the way through the season? Let’s hit key questions facing the Chiefs, Eagles, 49ers,
Bills, Bengals, Cowboys, Ravens, Lions, Dolphins and Jaguars.

You can scroll through the latest Super Bowl future odds from BetMGM below.

• San Francisco 49ers: What do they have in Purdy?
</item 57>

<item 58>
IPL 2024 Auction Live: Starc, Cummins in spotlight as Dubai set for ‘richie-rich’ carnival (Insidesport, 2023-12-18T23:30:00+00:00)
7:10 PM IST: The last accelarated round is set to begin soon. And it will be the last round of IPL 2024 Auction.

6:33 PM IST: Shreyas Gopal goes to MI for Rs 20 L

6:28 PM IST: Murugan Ashwin goes unsold

6:28 PM IST: M Siddharth is up next and there is a bidding war between RCB & LSG. RCB have pulled out and it’s LSG who bag Siddharth for 2.4 Cr.

6:25 PM IST: Manav Suthar to GT for 20 L.

6:25 PM IST: A lucky fan Karan Bahrat Tanna will help the auctioneer Mallika Sagar through the uncapped spinner category.

6:24 PM IST: Rasikh Dar goes to DC for Rs 20 L

6:21 PM IST: Ishan Porel is up next and he goes unsold.
</item 58>

<item 59>
Shohei Ohtani rumors tracker: Latest news, updates on Dodgers, Cubs & more as free agency short list emerges (Sporting News, 2023-12-01T22:05:46+00:00)
8

Source: J.P. Hoornstra, Dodgers Nation

The Blue Jays have reportedly won the sweepstakes for Ohtani. According to Dodgers Nation's J.P. Hoornstra, Ohtani has selected the Blue Jays. The official
details have not been reported, though the report indicated it will shatter Mike Trout's record 12-year, $426.5 million deal.

However, Sportsnet's Ben Nicholson-Smith reported Ohtani has not yet made his decision, and there is not a timeline, though he noted Toronto is a finalist.

Decision from Ohtani 'imminent'

Date: Friday, Dec. 8

Source: Jon Morosi, MLB Network

The wait could soon be over. MLB Network's Jon Morosi reported Ohtani is expected to make his decision soon, reporting it could come as early as Friday.
Coincidentally, Ohtani made his original decision to sign with the Angels on Dec.
</item 59>

<item 60>
Inter Miami friendly matches for 2024 preseason: Lionel Messi to play Newell's Old Boys, China tour cancelled (Sporting News, 2023-11-30T21:41:00+00:00)
The trip will see Inter Miami play a collection of top players from the Hong Kong First Division. The match will be played on February 4 at Hong Kong Stadium,
which seats approximately 40,000 fans, while the club will hold an open training session the day prior. Tickets go on sale December 15 on ticket exchange site
Klook.

While the match is the only one in Asia confirmed as of yet, Inter Miami's reference of the trip as a "tour of Asia" suggests more matches could be announced in
due time. It's notable that Inter Miami will indeed travel to Asia after their attempts to play matches in China back in November fell through.

"We're very excited to be visiting Hong Kong and indeed Asia for the very first time," explained Jorge Mas, Inter Miami CF Managing Owner. "From the very
beginning we set out to be a global club at Inter Miami.
</item 60>

<item 61>
NFL Best Bets Week 9: Colts clobber Panthers, Dolphins drop Chiefs in Germany (Sporting News, 2023-11-03T20:56:00+00:00)
MORE SUPERDRAFT DFS & FANTASY PROPS: How to play SuperDraft

This one should be a tightly-contested, high-scoring game — with heavy playoff implications, because we all know this could be an AFC Championship preview — so
expect Rice to be very busy through all four frames in Frankfurt. The Dolphins have allowed the fifth-most receptions and the 12th-most yards to wideouts this
season. If a bounce-back week is meant to be, Sir Rashee is our destiny.

Austin Ekeler, RB, Chargers @ Jets — OVER 29.5 receiving yards

Guess who's back? Back again...Ek is back....tell a friend. The Chargers finally got their best player back to full health, with Ekeler exploding for 123 yards
and a TD against the Bears last weekend. A whopping 94 of those 123 yards came through the air, as the PPR god gashed Chicago for chunk yardage a handful of
times.
</item 61>

<item 62>
IPL 2024 Auction Live: Starc, Cummins in spotlight as Dubai set for ‘richie-rich’ carnival (Insidesport, 2023-12-18T23:30:00+00:00)
Will the teams target him?

12.10 PM: As per a BCCI directive, all the IPL venues can’t hold any domestic game in February, and need to hand over the stadium to teams in first week of
March.

12.07 PM: Meanwhile, the IPL 2024 window starts on March 22. An early start to the tournament might force Ranji Trophy venues to shift.

12.04 PM: Harshal was released by RCB, but in the VHT, he got 18 wickets in 10 matches and scored 183 runs too. So, he would be considered for an all-rounder
role.

12.01 PM: Will the Vijay Hazare Trophy performances have an impact on the bidding? Will Harshal Patel get a bid? Will he be trusted with bowling in the death
overs again? We’ll find out in no time.
</item 62>

<item 63>
IPL 2024 Auction Live: Starc, Cummins in spotlight as Dubai set for ‘richie-rich’ carnival (Insidesport, 2023-12-18T23:30:00+00:00)
Also, the opening of the trade window could see some surprising moves.

9.20 AM: In great news for Delhi Capitals fans, Rishabh Pant will be part of the auction, and will make a comeback for next year’s IPL.

8.49 AM: In today’s auction, all eyes will be on Mitchell Starc, who could be back in the IPL fold after 2015. He could just be the biggest buy this time
around.

8.31 AM: Hello and welcome to our coverage of IPL 2024 Auctions. Who will attract the highest bid, who will go unsold? Find all the answers here at InsideSport.

The D-day is here! The Indian Premier League (IPL) 2024 auction is set to take place at Coca-Cola arena in Dubai on Tuesday. A total of 333 players will go
under the hammer. There are only 77 slots available including 30 overseas slots.

Auction Briefing ✅
</item 63>

<item 64>
The Best NBA Betting Sites and Apps for the 2023-24 Season (Sporting News, 2023-10-02T21:58:37+00:00)
What makes NBA betting special or unique?

Basketball odds are known to fluctuate more than those of other sports. The factors that play into those lines shifting can range from having only a few impact
players per team to the sheer frequency of games.

By following a single team, you can track its momentum swings, which players tend to get on hot or cold streaks, or how well they play at home vs. on the road.
You can use that information to your advantage for both pre-game and live wagers.

Similar categories of moneylines, spreads, totals, and NBA prop bets should appear across both formats.

The NBA is also special because of the number of bets available for every game, ranging from pre-game to live betting and parlays.

When you add up the standard bets, game props, player props, in-game betting, and more, there’s a staggering volume of bets for every NBA game at online
sportsbooks.
</item 64>

<item 65>
Top 25 MLB offseason trade candidates (Yardbarker, 2023-11-13T23:16:32+00:00)
Perhaps the offseason is a better time to consider moving India for a back-end starter.

The former Rookie of the Year is projected for a $3.7M salary and has three seasons of remaining arbitration control.

12. Eloy Jiménez, DH, White Sox

Jiménez no longer looks like a core piece for the White Sox. Various injuries have kept him off the field throughout his big league tenure. He only has two
seasons of 100+ games and hasn’t gotten to 500 plate appearances since his 2019 rookie year.

Jiménez was still an excellent hitter when healthy as recently as 2022, when he ran a .295/.358/.500 line over 84 games. His production fell this year, as he
posted a .272/.317/.441 slash with 18 homers over 489 trips to the dish.

That’s not especially imposing for a player who’s best suited at DH. Yet Jiménez has shown greater offensive upside that isn’t matched by many in this winter’s
free agent class.
</item 65>

<item 66>
MLB Winter Meetings tracker: Live updates on news, rumors, signings and trades for 2023 free agency (Sporting News, 2023-12-03T23:24:00+00:00)
Who will hand him that contract has been much more of a mystery. Little has been leaked about the top suitors for Ohtani beyond the usual suspects. Passan
reported that at least three teams initially believed to be in the running — the Mets, Rangers and Red Sox — are believed to be out now. The teams most likely
to still be in the mix are the Dodgers, Cubs, Blue Jays and Angels, with the Giants' status in the race for Ohtani unknown.

Star players could be traded

Date: Friday, Dec. 1

Source: Jeff Passan, ESPN

The free agency pool outside of Ohtani, Cody Bellinger, Blake Snell and Yoshinobu Yamamoto is a bit lacking in star power, but the trade market could ensure
several big-name players are on the move this offseason.
</item 66>

<item 67>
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
</item 67>

<item 68>
IPL 2024 Auction Live: Starc, Cummins in spotlight as Dubai set for ‘richie-rich’ carnival (Insidesport, 2023-12-18T23:30:00+00:00)
5:34 PM IST: Shahrukh Khan is up next and it’s a bidding war between GT & PBKS. It’s still between the two but the price has crossed 6Cr

5:34 PM IST: Arshin Kulkarni goes to LSG for Rs 20 L

05:30 PM IST: Sarfaraz Khan is up next and he goes unsold.

05:28 PM IST: KKR pick Angkrish Raghuvanshi for base price of Rs 20 L

05:26 PM IST: Delhi join the race for Sameer Rizvi and the price is up at Rs 8 Cr. Finally, CSK have Sameer at 8.4 Cr.

05:24 PM IST: It’s still between CSK and GT and the Sameer Rizvi has breached 6 Crore mark already. He was outstanding in UP T20 League.
</item 68>

<item 69>
Top 25 MLB offseason trade candidates (Yardbarker, 2023-11-13T23:16:32+00:00)
While the offseason has gotten rolling, trade season hasn’t quite arrived. The Tigers acquired Mark Canha from Milwaukee in the biggest swap of the first couple
weeks. Otherwise, the GM Meetings simply served to set the stage for future transactions.

That’ll surely involve some notable trades. Unlike the summer deadline, projecting which players will change hands is difficult at this stage of the offseason.

Aside from the A’s, there aren’t any teams clearly in rebuild mode. Clubs like the Rockies, Royals, White Sox, Nationals and Angels have uphill paths to
contention, yet none has indicated they’re prepared to punt on the 2024 season entirely.

The Padres, Twins, Rays, Brewers and Guardians are all aiming to contend but have questions about their payroll. That’s standard operating procedure for Tampa
Bay, Milwaukee and Cleveland. San Diego and, to a lesser extent, Minnesota have shown a willingness to spend in recent years but are scaling back — in both
cases, likely tied to their uncertain local television rights contracts.
</item 69>

<item 70>
IPL 2024 Auction Live: Starc, Cummins in spotlight as Dubai set for ‘richie-rich’ carnival (Insidesport, 2023-12-18T23:30:00+00:00)
IPL 2024 Auction Live: The auction of the Indian Premier League (IPL) 2024 is slated to happen on December 19 in Dubai. Follow here for live updates.

IPL 2024 Auction is over. And it’s a record breaking day in IPL history. For the first time ever, two players have breached the Rs 20 Cr mark with Mitchell
Starc and Pat Cummins — two Australian pacers leading the money charts. Cummins went to Sunrisers Hyderabad for Rs 20.50 Cr but the record only lasted for 30
minutes as Kolkata Knight Riders broke the bank for Mitchell Starc, paying a whopping Rs 24.75 Cr. However, uncapped Indians such as Shubham Dubey and Sameer
Rizvi too stole the show, bagging big contracts for their performances in regional T20 leagues.

A total of 72 players including 30 overseas players were sold for Rs 230.45 Cr combined.
</item 70>

<item 71>
Inter Miami season tickets: Lionel Messi demand causes 2024 prices soar to most expensive in world (Sporting News, 2023-10-04T22:12:56+00:00)
Meanwhile, another nearby rival, Atlanta United, will feature its cheapest season ticket for $605 in 2024, or just $525 for founding members.

Inter Miami season-ticket glitch causes scare

Already, price increases have Inter Miami season ticket holders on edge, but a computer glitch saw supporters fed an even bigger scare.

Mike Ryan, a Miami local who regularly appears on the radio program The Dan LeBatard Show, posted on social media his shock when he received a 2024 renewal for
$30,600 for his two seats, which in 2023 cost just $6,802. Ryan then posted a follow-up a few hours later that stated he was contacted by Inter Miami
representatives who indicated that pricing was incorrect thanks to a computer glitch that sent supporters quotes for additional seats they did not actually
have.
</item 71>

<item 72>
ICC World Cup 2023 Most Runs and Wickets: Full List of top 10 batsmen and bowlers in 2023 edition of cricket World Cup, Know where Virat Kohli, Rohit Sharma,
Shami, Bumrah, rank (Zee Business, 2023-11-18T15:51:59+00:00)
1. Mohammad Shami, India

Shami announced his return to the World Cup with a bang, picking a fifer in the very first match he played for India. He has picked up 24 wickets so far in just
six matches, conceding just 257 runs. He has picked up three five-wicket hauls including a seven-wicket haul against New Zealand in the semi-final on Wednesday,
November 15 at the Wankhede Stadium in Mumbai.

Catch the latest stock market updates here. For all other news related to business, politics, tech, sports, and auto, visit Zeebiz.com.
</item 72>

<item 73>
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
</item 73>

<item 74>
N.F.L. Executives on the Biggest Questions Facing Super Bowl Contenders (The New York Times, 2023-10-16T23:58:53+00:00)
There isn’t a Josh Allen on the Giants or Vikings.

Minnesota in particular finds itself in an interesting spot, with Kirk Cousins approaching free agency and playing well enough, most likely, to keep the Vikings
from climbing too high in the draft order.

Advertisement

“They already gave a contract to (tight end) T.J. Hockenson, and they are going to give one to (receiver) Justin Jefferson,” an exec said. “Now, what? Are you
going into the rookie pool and taking the fourth-best quarterback in the draft? You can look like Atlanta with (Desmond) Ridder pretty quick.”

6. Two-minute drill: There were already many ways to win a game before the Dolphins invented another one.

The Dolphins were one of 223 teams since 2000 to be favored by at least 13.5 points in a regular-season or playoff game. Seventeen of those 223 teams fell
behind by 14 or more. Six of the 17 won anyway.
</item 74>

<item 75>
MLB free agency tracker: Live updates on news, rumors, signings and trades after 2023 Winter Meetings (Sporting News, 2023-12-23T23:54:00+00:00)
And he is clearly looking for a top-of-the-market contract. Rogers reported sources indicate Bellinger's agent, Scott Boras, is seeking a deal worth well over
$200 million for Bellinger, with one source saying he is "not budging."

Rogers went on to note that some believe the Cubs won't be a team willing to pay a player that type of money until he's 40 years old, while a team like the Blue
Jays might given their desperation to round out the roster.

Padres closing in on contract for Yuki Matsui

Date: Tuesday, Dec. 18

Source: Yuki Yamada, Sankei Sports

The Padres are nearing a deal for one of the top Japanese pitchers on the market. Per Sankei Sports' Yuki Yamada, the Padres are "close to signing" Rakuten
Golden Eagles' reliever Yuki Matsui to a deal.
</item 75>

<item 76>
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
</item 76>

<item 77>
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
</item 77>

<item 78>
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
</item 78>

<item 79>
IPL 2024 Auction Live: Starc, Cummins in spotlight as Dubai set for ‘richie-rich’ carnival (Insidesport, 2023-12-18T23:30:00+00:00)
He was outstanding in UP T20 League.

05:20 PM IST: Right handed Suresh Raina Sameer Rizvi is up and it’s a bidding war between CSK and GT.

05:20 PM IST: Manan Vohra, Sourav Chauhan and Priyansh Arya go unsold.

05:17 PM IST: Time for the uncapped players. Subham Dubey joins Rajasthan Royals for 5.8 crore after intense bidding war between DC and RR.

05:07 PM IST: And we are back after an hour break. We are ready for the second phase of the auction.

04:00 PM IST: The capped players are done and now it is time for a break.

3:56 PM IST: Adil Rashid is up next. And he remains unsold.

3:55 PM IST: Spinners set is up next.
</item 79>

<item 80>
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
</item 80>

<item 81>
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
</item 81>

<item 82>
N.F.L. Executives on the Biggest Questions Facing Super Bowl Contenders (The New York Times, 2023-10-16T23:58:53+00:00)
He is regulated to pass from the pocket, but you are taking away the biggest weapon the offense had when you do that. Odell (Beckham) is not that guy anymore.
Who are you truly afraid of on that offense? Nobody but Lamar, and if you are not using Lamar in a certain capacity, he becomes just like the rest of these
quarterbacks around the league — hit or miss.”

• Jacksonville Jaguars: Are they ready for prime time?

What I think: Trevor Lawrence’s knee injury was the big concern coming out of Sunday. If he’s out, expectations shift dramatically. More than the other AFC
contenders, the Jaguars seem early in their life cycle, still finding their way. That makes them a little harder to trust in big spots but also leaves greater
space for growth. Let’s hope those test results on Lawrence’s knee come back clear.

Exec comment: “I like Jacksonville. Doug (Pederson) has a championship pedigree. This team is relatively young. They are scrappy.
</item 82>

<item 83>
IPL 2024 Auction Live: Starc, Cummins in spotlight as Dubai set for ‘richie-rich’ carnival (Insidesport, 2023-12-18T23:30:00+00:00)
3:21 PM IST: Delhi have joined the race for Umesh Yadav at 5.2 Cr.

3:21 PM IST: Umesh Yadav is up next and it’s a bidding war between SRH and GT. He has already breached 4 Cr mark.

Patty Cummins. You beauty. You deserve every Penny put out there Champ. Win the Big ones you get International Respect. Take a Bow. 🍾🍾🍾 #iplauction2024 #IPL —
Ravi Shastri (@RaviShastriOfc) December 19, 2023

3:21 PM IST: RCB have their man Alzarri Joseph for 11.50 Cr.

3:18 PM IST: RCB have joined the race to breach 10 Cr mark for Alzarri Joseph.

3:17 PM IST: Alzarri Joseph is up next and DC & CSK are in a bidding war.
</item 83>

<item 84>
Is the Coverage on Taylor Swift and Travis Kelce’s Romance Nothing but Hype or a Pivotal Shift in NFL’s Century-Old Game Plan Towards Global Recognition?
(Essentially Sports, 2023-10-25T21:30:41+00:00)
However, the NFL does not just want to stop at $18 billion. It wants to become a $27 billion league in 4 years. But it must address a few skeletons in its
closet before reaching that goal.

If you were around in the 1970s (that would make you at least 50 years old today), you would know that the NBA did not have the mass appeal that it enjoys now.
With average game attendance hovering around 8,000 a game, it was one of the darkest periods of the basketball league. Drug abuse, brawls on the hardwood court
that sometimes spilled over onto coaches and players – it wasn’t a pretty sight. As reported in the Washington Post, even though there are no reliable figures
on cocaine use by players, “estimates by people in the game range from 40 percent to 75 percent.”
</item 84>

<item 85>
MLB Winter Meetings tracker: Live updates on news, rumors, signings and trades for 2023 free agency (Sporting News, 2023-12-03T23:24:00+00:00)
Morosi reports Shohei Ohtani is "likely to decide on a team within the next week," according to a source.

Status quo on Yankees' Juan Soto trade talks

Date: Sunday, Dec. 3

Source: Jon Heyman, New York Post

The Yankees reportedly are pushing hard to acquire Juan Soto from the Padres, but Heyman says the teams haven't spoken since San Diego requested a six-player
package in return for Soto and Trent Grisham. That ask included pitchers Michael King and Drew Thorpe, who the Yankees aren't inclined to move. Stay tuned...

Shohei Ohtani field growing smaller

Date: Friday, Dec. 1

Source: Jeff Passan, ESPN

It has been expected since before he hit free agency that Ohtani would set the record for the largest fully guaranteed contract in North American sports
history, with Passan reporting the deal could reach as much as $600 million.
</item 85>

<item 86>
NFL Best Bets Week 9: Colts clobber Panthers, Dolphins drop Chiefs in Germany (Sporting News, 2023-11-03T20:56:00+00:00)
MORE WEEK 9 BETTING: Against the spread | Moneyline | Top props

We don't view sports betting as a gamble. With the right mindset, strategies, and preparedness, we see it as an investment — and we're loving our return on
investment through seven weeks. That's why we don't just call this thing of ours a hobby — rather, it's a second job that allows us to punch in while we're
sitting on our couch.

Your goal is to boost your bankroll, and our top priority is to help you achieve that goal. That's why we put in a ton of statistical research, attack all the
angles, uncover all the betting trends, and pinpoint value across all the sports betting sites each week.

This weekend's slate features a plethora of lucrative opportunities for bettors. So, let's go get that money and reveal our best moneyline, spread, over/under,
and SuperDraft player prop bets for Week 9 of the 2023 NFL season.
</item 86>

<item 87>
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
</item 87>

<item 88>
IPL 2024 Auction Live: Starc, Cummins in spotlight as Dubai set for ‘richie-rich’ carnival (Insidesport, 2023-12-18T23:30:00+00:00)
9:05 PM IST: It’s a wrap. A total of Rs 230.45 Cr have been spent for 72 players combined.

9:00 PM IST: Sourabh Chauhan to RCB for Rs 20 L

9:00 PM IST: South African Nandre Burger goes to RR for Rs 50 L

8:59 PM IST: Avinash Rao Aravely to CSK for 20 L

8:54 PM IST: Abid Mushtaq to RR for 20 L.

8:54 PM IST: Swastik Chikara goes to DC and with that Rishabh Pant & Co complete the squad.

8:51 PM IST: English bowler Gus Atkinson goes to KKR for Rs 1 Cr.

8:50 PM IST: Mohammad Nabi has a new home at Mumbai Indians for Rs 1.5 Cr.
</item 88>

<item 89>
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
</item 89>

<item 90>
IPL 2024 Auction Live: Starc, Cummins in spotlight as Dubai set for ‘richie-rich’ carnival (Insidesport, 2023-12-18T23:30:00+00:00)
3:35 PM IST: KKR & GT have joined the race at 13 Cr. DC and MI are out of the race. RCB are awfully silent.

3:32 PM IST: It’s Rishabh Pant who is leading the bid for DC and he wants Mitchell Starc at any cost. Not so long ago, he was up against Starc in Australia,
facing his fiery deliveries.

3:28 PM IST: Mitchell Starc is up next. It’s a all-out bidding war between MI and DC.

3:28 PM IST: LSG win the bidding war for Shivam Mavi at Rs 6.4 Cr.

3:28 PM IST: Shivam Mavi is up next and it’s a battle between RCB and LSG. He has breached 6 Cr mark.

3:21 PM IST: Gujarat Titans finally have Umesh Yadav for Rs 5.8 Cr.
</item 90>

<item 91>
Top 25 MLB offseason trade candidates (Yardbarker, 2023-11-13T23:16:32+00:00)
They’re already light on consistent hitting beyond Aaron Judge. On the surface, trading their second-best hitter seems counterintuitive.

The big question is whether the front office believes Oswald Peraza is capable of stepping into an everyday second base role in 2024. If they feel the
23-year-old is ready, trading Torres to clear spending room while bringing back outfield or pitching help makes sense.

11. Jonathan India, 2B, Reds

The Reds’ infield surplus has fueled trade speculation on India back to the deadline. Cincinnati didn’t seem inclined to make that move midseason, pointing to
India’s role as a clubhouse leader. While that’s certainly still a factor, he didn’t hit well down the stretch and finished the year with a middling
.244/.338/.407 batting line. He’s a well below-average keystone defender.

There’s an argument the Reds are better off relying on an up-the-middle tandem of Matt McLain and either Noelvi Marte or Elly De La Cruz.
</item 91>

<item 92>
Shohei Ohtani rumors tracker: Latest news, updates on Dodgers, Cubs & more as free agency short list emerges (Sporting News, 2023-12-01T22:05:46+00:00)
He added there are believed to be five teams in the running for Ohtani.

Ohtani decision coming this week

Date: Dec. 3

Source: Jon Morosi, MLB Network

With the winter meetings set to begin in Nashville, it seems a resolution is near for Ohtani. MLB Network's Jon Morosi reports the superstar is "likely to
decide on a team within the next week," according to a source.

Ohtani race starting to clear up

Date: Dec. 1

Source: Jeff Passan, ESPN

Two days before the start of the winter meetings, the picture on Ohtani is beginning to clear a bit more. ESPN's Jeff Passan reported the Rangers, Red Sox and
Mets appear to be out of the running for Ohtani, while the Dodgers, Cubs, Blue Jays and Angels remain in the mix. The Giants are considered to be an unknown.
</item 92>

<item 93>
IPL 2024 Auction Live: Starc, Cummins in spotlight as Dubai set for ‘richie-rich’ carnival (Insidesport, 2023-12-18T23:30:00+00:00)
And DC have won the bidding war at Rs 7.2 Cr.

6:07 PM IST: CSK and GT are engaged in a bidding war for Kumar Kushagra. DC have joined in the race.

6:05 PM IST: Delhi Capitals have picked up a backup wicketkeeper Ricky Bhui for Rs 20 L

6:00 PM IST: England’s Tom Kohler-Cadmore goes to RR for Rs 40 L.

6:00 PM IST: Back after the break and it’s uncapped wicketkeepers’ set.

5:45 PM IST: Ramandeep Singh goes to KKR at base price of Rs 20 L

5:41 PM IST: Shahrukh Khan has once again bagged big bucks but he has a new home in Gujarat Titans for 7.4Cr.

5:41 PM IST: And Punjab Kings have pulled out of the race at 6.2 Cr.
</item 93>

<item 94>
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
</item 94>

<item 95>
How to tackle Black Friday shopping like a boss (Polygon, 2023-11-12T15:00:00+00:00)
However, it likely won’t be the last opportunity for you to save. As someone who’s been covering deals for The Verge and Polygon for years, I’m shocked by how
often I see these low prices, often spoken of as if they’re a flash in the pan, extending through much of December. That said, it’s more likely that price cuts
on products you want can go by unnoticed unless you’re tracking deals yourself.

Track deals yourself

We love to tell you about great deals. But there’s a limit to the kind of products that we write about, and the ones that we see. If you’re not comfortable
leaving it up to the chance that we’re going to tell you about price cuts on the products you really want, you have the power to track deals with relative ease.

If you only shop on Amazon, CamelCamelCamel remains one of the best tools for tracking price changes and history for products.
</item 95>

<item 96>
MLB Winter Meetings tracker: Live updates on news, rumors, signings and trades for 2023 free agency (Sporting News, 2023-12-03T23:24:00+00:00)
Cubs losing optimism in signing Ohtani

Date: Tuesday, Dec. 5

Source: Bob Nightengale, USA Today

The Cubs have been viewed as one of Ohtani's likeliest destinations for a while. It appears that might no longer be the case. USA Today's Bob Nightengale
reported one high-ranking executive believes the Cubs' optimism of signing Ohtani "has now significantly wanted." The report stated that leaves the Dodgers,
Blue Jays, Angels and Giants as the remaining finalists.

Ohtani has 'positive feeling' about Blue Jays

Date: Tuesday, Dec. 5

Source: Jon Heyman, The New York Post

The Blue Jays reported met with Ohtani on Monday, but even before he went to talk with the team, Ohtani reportedly had a "positive feeling about Toronto," along
with other cities and teams, including the Dodgers. He has been linked to Toronto and Los Angeles throughout the process.
</item 96>

<item 97>
Inter Miami friendly matches for 2024 preseason: Lionel Messi to play Newell's Old Boys, China tour cancelled (Sporting News, 2023-11-30T21:41:00+00:00)
According to Argentine journalist German Balcarce of River Plate publication RMG, the match will take place on January 20 and will be played at AT&T Stadium,
the home of the Dallas Cowboys. However, with the El Salvador friendly, which is confirmed by the club, happening literally the day before in El Salvador, it
would be impossible for Inter Miami to play this match as reported unless they split the squad.

The match would supposedly be the second leg of a two-part trip for River Plate, who will also meet Liga MX club Deportivo Guadalajara (formerly Chivas) on
January 17 at the same venue. This will be updated with any additional information on whether this match will be moved to another day or nixed entirely.
</item 97>

<item 98>
IPL 2024 Auction Live: Starc, Cummins in spotlight as Dubai set for ‘richie-rich’ carnival (Insidesport, 2023-12-18T23:30:00+00:00)
2:12PM IST: Pat Cummins becomes most expensive player of IPL. SRH bag Australia captain for Rs 20.50 Cr

2:05 PM IST: Pat Cummins is up next and it’s a bidding war between CSK and MI. RCB have joine dthe race at 5 Cr. SRH have joined at 8 Cr.

2:00 PM IST: Azmatullah Omarzai goes to GT for Rs 50 lakh.

2:00 PM IST: SRH and CSK are in a bidding war for Shardul Thakur. With SRH pulling out, CSK have their all-rounder for Rs 4Cr. It’s a homecoming for Shardul.

2:00 PM IST: Shardul Thakur is up next and CSK have jumped in.

1:55 PM IST: CSK, DC and PBKS are in a bidding war for Rachin Ravindra.
</item 98>

<item 99>
Why is Brock Purdy called Mr. Irrelevant? Story behind 49ers QB's nickname explained (Sportskeeda, 2023-10-10T22:30:20+00:00)
Deebo Samuel or Odell Beckham Jr.? Check out our experts' Start/Sit projections for Week 16

NFL Predictions 2023-24 × Game Rules Prizes How to Play Join our free-to-play NFL prediction game & stand a chance to win incredible prizes Login is mandatory
to be eligible for prizes Terms & Conditions For more information, check out our For Top 10 on the Leaderboard How to claim prize + - Only Top 10 ranked winners
in the Leaderboard are eligible for rewards 1. Winners will have to update their phone number and email ID on their profile page before 1st April 2024. Not
doing so, will make them ineligible for prizes. 2. Sportskeeda's team will contact the winners (from email-id: [email protected] ) on their updated email ID
after 1st April. Please note that next set of instructions will be sent to the updated Email IDs only. Steps to Update Profile Details 1.
</item 99>

<item 100>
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
</item 100>
=== END ITEM id=c97f5714175a0994 ===
