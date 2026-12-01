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

=== ITEM id=7c506e886c922f97 ===
Gold sentences and facts:
Sentence 0: The official details have not been reported, though the report indicated it will shatter Mike Trout's record 12-year, $426.5 million deal.
  Fact 0.0: The official details have not been reported.
  Fact 0.1: The report indicated the deal will shatter Mike Trout's record 12-year, $426.5 million deal.
Sentence 1: According to ESPN's Jeff Passan, the deal is for $42 million over three years with a club option for a fourth year and an opt out after his second season with the club.
  Fact 1.0: According to ESPN's Jeff Passan, the deal is for $42 million.
  Fact 1.1: According to ESPN's Jeff Passan, the deal is over three years.
  Fact 1.2: According to ESPN's Jeff Passan, the deal includes a club option for a fourth year.
  Fact 1.3: According to ESPN's Jeff Passan, the deal includes an opt out after his second season with the club.

Retrieved items:
<item 1>
Top 25 MLB offseason trade candidates (Yardbarker, 2023-11-13T23:16:32+00:00)
20. Brandon Drury, 2B, Angels

The Halos signed Drury to a two-year free agent deal last winter. The righty-hitting infielder turned in a nice season, connecting on 26 home runs with a
.262/.306/.497 line across 523 plate appearances. Next year’s $8.5M salary looks like strong value, particularly in an offseason where the supply of
up-the-middle players is thin.

The Angels probably aren’t kicking off a rebuild. They could do a shorter-term retool if Ohtani walks, or they could simply look to move Drury for pitching
while turning second base to Luis Rengifo and/or an external acquisition.

21. Brendan Donovan, 2B, Cardinals

Donovan is a longer shot trade possibility if the Cards move a controllable hitter for starting pitching. He’s more valuable than Carlson and less likely to be
on the move.

At the same time, he’d net a clearer rotation upgrade if St.
</item 1>

<item 2>
MLB free agency tracker: Live updates on news, rumors, signings and trades after 2023 Winter Meetings (Sporting News, 2023-12-23T23:54:00+00:00)
Dodgers sign Yamamoto to $325 million contract

Date: Tuesday, Dec. 19

Source: ESPN's Jeff Passan, YES Network's Jack Curry

The Yamamoto sweepstakes are over, as the Dodgers have reportedly signed the Japanese ace to a 12-year, $325 million. It's the largest MLB deal for a pitcher,
surpassing Gerrit Cole's deal with the Yankees by $1 million. Los Angeles' incredible offseason continues, as Yamamoto joins Shohei Ohtani on the defending NL
West champs.

Giants out of Yamamoto sweepstakes

Date: Thursday, Dec. 21

Source: Alex Pavlovic, NBC Sports Bay Area

The Giants made a hard push to land Yamamoto, but according to NBC Sports Bay Area's Alex Pavlovic, San Francisco has been notified that the team is out of the
bidding to land the Japanese ace.
</item 2>

<item 3>
NASCAR Might Have Just Saved Themselves With the $7.7 Billion Media Rights Deal (Essentially Sports, 2023-12-01T20:55:57+00:00)
Oct 8, 2023; Concord, North Carolina, USA; Cars crowd into turn four after a restart during the Bank of America Roval 400 at Charlotte Motor Speedway Road
Course. Mandatory Credit: Jim Dedmon-USA TODAY Sports

There is no denying how the new media rights deal has stunned the NASCAR community. With many still trying to digest it, the deal has undoubtedly given rise to
divided opinions. While the figure of $7.7 billion sounds lucrative, there seems to be more to it than what meets the eye.

America’s Favorite Video Today

It is public knowledge that NASCAR officials invested plenty of time in negotiating the media rights deal. To secure an average annual revenue of $1.1 billion
is something, especially when the sport is supposedly on the wane. However, it looks like the sanctioning body has made it count when it mattered the most.

Is the new media rights deal a game-changer for NASCAR?
</item 3>

<item 4>
Yankees Gear Up for 2024 Season After Horrendous Year, But Could Letting This Star Go Spell Another Big Mistake? (Essentially Sports, 2023-10-10T22:30:19+00:00)
It will be interesting to see how the most successful team approaches this. Will they be able to find genuine replacements on the market? Only time will tell.
His trading is not worth it for the Yankees, which will further reduce the options in the outfield. With rookies and the farm not compensating for the demand,
it would be a big ask for them to fulfill. With Jasson Dominguez Anthony Rizzo , and DJ LeMahieu

Watch the Story: Ranking the New York Yankees Biggest World Series Failures
</item 4>

<item 5>
M.L.B. Superstar Shohei Ohtani to Sign $700 Million Deal With Dodgers (The New York Times, 2023-12-09T22:04:02+00:00)
Only one team could secure Ohtani’s services. He will now be compensated for both his immense talent and his unparalleled star power. His contract eclipsed the
$360 million record for free agents set last winter by New York Yankees slugger Aaron Judge and also surpassed the record-setting $426.5 million extension from
Ohtani’s former Angels teammate Mike Trout. His achievement exceeded even those outside of baseball, topping the $450 million contract inked by Kansas City
Chiefs quarterback Patrick Mahomes. Ohtani has outpaced even soccer star Lionel Messi’s $674 million contract — signed in 2017 when he was with FC Barcelona.

His individual brilliance was not enough to lift the Angels into the postseason. With the Dodgers, Ohtani will now have an opportunity to add collective
hardware to his trophy case. The Dodgers have won the National League West in 10 of the past 11 seasons, topped 100 victories in five of the past six full
seasons and won the World Series in 2020.
</item 5>

<item 6>
Shohei Ohtani rumors tracker: Latest news, updates on Dodgers, Cubs & more as free agency short list emerges (Sporting News, 2023-12-01T22:05:46+00:00)
Those two would be the biggest supporting bats in the lineup around Ohtani. However, both are free agents after the 2025 season, and given the added payroll of
signing Ohtani, it's possible Toronto would view keeping the other two phenoms as too pricey.
</item 6>

<item 7>
Totals Betting - What is an Over/Under Bet? (Sporting News, 2023-11-01T22:08:31+00:00)
When you see a total, such as 210.5 in a basketball game, it represents the combined score anticipated from both teams. Beside this number, you'll typically
find "over" and "under" options.

If you believe the actual combined score will surpass this number, you'd bet on the "over." Conversely, if you think it will be less, you'd choose the "under."
Accompanying these options are odds that indicate the payout for the bet.

For instance, odds of -110 (extremely common) mean you'd need to wager $110 to win an additional $100. Evaluating both the total and the associated odds is
crucial for informed betting decisions.

Related Pages:
</item 7>

<item 8>
Top 25 MLB offseason trade candidates (Yardbarker, 2023-11-13T23:16:32+00:00)
16. Mariners SP

We initially had Bryan Woo in this spot. It could just as easily have been Bryce Miller or Emerson Hancock, so we’ll cheat and just mention the Seattle rotation
in general.

They’re almost certainly not going to trade George Kirby. It’d take a lot to pry away Logan Gilbert. Moving any of Woo, Miller or Hancock could be more
appealing for a front office that is looking for ways to add long-term offensive upside.

None of that trio has even reached one year of major league service. Hancock only has three big league starts under his belt. Miller and Woo spent more time in
the rotation this year, starting 25 and 18 games respectively. They both turned in mid-rotation results.

Other clubs probably have differing opinions on which right-hander they prefer. (The Mariners likely have their own slight preferences.) They’d all have
significant value if president of baseball operations Jerry Dipoto decided to move one for a bat.

17.
</item 8>

<item 9>
Top 25 MLB offseason trade candidates (Yardbarker, 2023-11-13T23:16:32+00:00)
15. Randy Arozarena, LF, Rays

Arozarena hasn’t been the subject of the same level of trade speculation as Glasnow has. There’s an argument the Rays should be more willing to move the
All-Star outfielder if they’re looking to create payroll room.

Tampa Bay has greater depth in the outfield than they do on their injury-riddled pitching staff. Josh Lowe, Jose Siri, Harold Ramírez, Luke Raley and Manuel
Margot are all on hand. (Margot has come up in trade rumors as well.)

None of those players is as good as Arozarena. Trading star players for younger talent is familiar territory for the Tampa Bay front office though. Arozarena is
projected for a $9M arbitration salary and controllable for three seasons. He’d have significant trade value if the Rays were to consider moving him.

16. Mariners SP

We initially had Bryan Woo in this spot.
</item 9>

<item 10>
Shohei Ohtani rumors tracker: Latest news, updates on free agent's MLB future (Sporting News, 2023-11-27T21:20:11+00:00)
'Money's great, but winning's better'

Date: Nov. 21

Source: Max Scherzer, Rangers pitcher on Foul Territory

OK, so this isn't necessarily a rumor, but an example of how much players would love for Ohtani to join their team. Scherzer was a guest on Foul Territory on
Monday.

"Money's great, but winning's better."



Max Scherzer shares his pitch for Shohei Ohtani to join the @Rangers 🏆



▶️ https://t.co/6KoSRqSgk2 pic.twitter.com/PHW2jHWj6C — Foul Territory (@FoulTerritoryTV) November 20, 2023

Maybe Ohtani won’t sign quite so soon after all

Date: Nov.
</item 10>

<item 11>
NASCAR Might Have Just Saved Themselves With the $7.7 Billion Media Rights Deal (Essentially Sports, 2023-12-01T20:55:57+00:00)
Stern then pointed out how the media rights revenue plays a key role in sports as he used the MLS as an example.

He said, “You look at MLS. MLS takes a big deal with Apple, almost all of their games behind the Apple TV’s paywall. That was the money they could get and they
had to deliver for their industry. Their industry is expected to be a growing business and one of the most sporting ways to be a growing business in sports is
to have growing media rights revenue.”

While he explained that it was a similar case with NASCAR, he added one more angle because of which this deal possibly materialized. It is no secret that the
cable universe has been declining. As Stern discussed, every quarter, there is a drop in a couple of percentages of subscribers, which is very concerning.

This is one of the reasons why NASCAR did not want to gamble solely on cable users.
</item 11>

<item 12>
Golden State's draft misses are starting to add up (Yardbarker, 2023-11-29T20:41:32+00:00)
But using three lottery picks and coming away with maybe one fringe rotation player would doom any franchise that doesn’t have Steph Curry.

For years, these picks and players have been a luxury for the Warriors, but the age problem is coming to a head. Thompson will be a free agent in seven months,
Paul’s contract for next season is not guaranteed and Green’s new contract, though a bargain now, might not look as great when he’s 37 years old.

Maximizing what’s left of Curry’s championship window will prompt some tough decisions. The Warriors might have to cut bait on the two remaining lottery picks
who shared a stage two years ago, Kuminga and Moody. Either one could have value as a “second draft” candidate for a younger team. For instance, Kuminga’s $6
million salary can be added to Payton to build $14.7 million in outgoing salary. Moody’s $3.9 million is some sugar to sweeten a deal for any of Golden State’s
higher-priced players.
</item 12>

<item 13>
Top 25 MLB offseason trade candidates (Yardbarker, 2023-11-13T23:16:32+00:00)
It was the first time he stayed healthy for a 162-game schedule. The result was a season that’ll get him down-ballot MVP support.

Robert is a prime-aged superstar and, unlike Soto or Burnes, he’s nowhere near free agency. He’ll make $12.5M next year, $15M in 2025 and is controllable via
$20M team options for 2026-27. Trading Robert would signify a complete teardown that the Sox probably don’t want. Yet the haul would be astronomical if they
decided to go in that direction.

25. Pete Alonso, 1B, Mets

Alonso was the subject of early offseason trade speculation. With the Mets projecting a less active offseason and placing a priority on 2025, it wasn’t out of
the question he could be available. Alonso is projected for a $22M arbitration salary and will be a free agent after next year.

New York has subsequently walked back some of their statements about a possible retool.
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
Amidst Managerial Shake-Ups, These 5 MLB Teams Are Looking for a New Leader: Who Are the Top Candidates? (Essentially Sports, 2023-10-30T22:30:39+00:00)
That said, the skipper market is abuzz!

Starting With The Los Angeles Angels

ADVERTISEMENT Article continues below this ad

After Joe Maddon was relieved of his managerial duties, Phil Nevin signed up as the interim manager for the remaining 106 games of 2022. Post that, he went on
to sign a one-year contract to manage the Angels in 2023, and the interim tag was lifted. Nevin’s 2024 club option was rejected by the Halos, who underwent
partial two seasons of 119-149 (.444) play under his supervision. Since this was a non-negotiable, the seat stands vacant.

The biggest challenge in this scenario is that the Angels star, Shohei Ohtani is yet to reveal which team he would be joining. In case the Angels re-sign the
two-way phenom, the manager would get to head the roster with the 2021 MVP and Mike Trout. A once in a lifetime opportunity.
</item 15>

<item 16>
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
</item 16>

<item 17>
Yankees Gear Up for 2024 Season After Horrendous Year, But Could Letting This Star Go Spell Another Big Mistake? (Essentially Sports, 2023-10-10T22:30:19+00:00)
Also, given he is currently in arbitration with the Yankees, it adds to his trade chances. The reason is that the team won’t want to lose the opportunity to
cash in some money from his trade. The decision appears promising as the team seeks a shift, but the data tells a different story. Gleyber Torres’s Exit Becomes
the Talk of the Town as the Yankees Look for a Rebuild The New York Yankees have been in the news since the league stage ended. First, because of the
possibility of a third-party audit, which was later shunted out. Later, the comments from Aaron Judge brought a lot of attention to the workings of the team,
conflicts, and divisions between the core four. Now it’s the assumptions of changes with the idea of cutting down the $300 million budget for the next season.
One name that is making the rounds for an exit is Gleyber Torres.
</item 17>

<item 18>
MLB free agency tracker: Live updates on news, rumors, signings and trades after 2023 Winter Meetings (Sporting News, 2023-12-23T23:54:00+00:00)
He joins a catching room that also features breakout 2023 rookie Patrick Bailey and Joey Bart. Bart is out of minor-league options, and could be on the
outside-looking-in to a 2024 Opening Day roster spot if the Giants decide to have only two catchers on the active roster.

Pirates add to rotation, sign Martin Perez

Date: Monday, Dec. 18

Source: Jason Mackey, Pittsburgh Post-Gazette

Pittsburgh continues to add to its rotation this offseason. The Pirates have reportedly agreed to a one-year, $8 million deal with former Ranger starter Martin
Perez. He was used as a swing man in 2023, making 20 starts and 35 total appearances, pitching to a 4.45 ERA with 93 strikeouts and 49 walks in 141.2 innings en
route to winning a WorldSeries ring.
</item 18>

<item 19>
49ers cap space 2024: Why Chase Young trade may not be a pure rental for San Francisco (Sporting News, 2023-10-31T22:22:43+00:00)
That bonus is allowed to be prorated over the duration of the contract, so it spreads what would be a high, one-year cost out into a moderate cost over several
years.

Typically, players who have their contracts restructured have high cap hits and high base salaries. So, in looking at the 49ers' highest-paid players for 2024,
there are a few options for restructures, as you can see below.

Player 2024 cap hit Base salary Dead cap hit Trent Williams $31.7 million $20.1 million $29.9 million Arik Armstead $28.6 million $17.4 million $25.9 million
Deebo Samuel $28.6 million $21 million $26.5 million Fred Warner $24.5 million $15.3 million $25.6 million George Kittle $22 million $13.4 million $18.9 million
Charvarius Ward $17.9 million $12.6 million $17.
</item 19>

<item 20>
MLB Winter Meetings tracker: Live updates on news, rumors, signings and trades for 2023 free agency (Sporting News, 2023-12-03T23:24:00+00:00)
It appears the team could be close to landing the biggest trade acquisition of the offseason. YES' Jack Curry reported the Yankees have "intensified efforts" to
trade for Soto and that a deal "is likely." He expects New York to deal four or five players.

Additionally, WFAN's Brandon Tierney reported YES was told by the team to prepare for a 2 p.m. ET emergency "Hot Stove Show" and that there is a chance the
Yankees complete the deal by lunch.

Orioles 'close to deal' with reliever Craig Kimbrel

Date: Wednesday, Dec. 6

Source: Ken Rosenthal, The Athletic and Joel Sherman, New York Post

The Orioles are said to be "close" to a deal with free agent and former Phillies closer Kimbrel, Rosenthal reported Wednesday morning.

Baltimore will be without All-Star closer Felix Bautista for the entire 2024 season after receiving Tommy John surgery in October.
</item 20>

<item 21>
Shohei Ohtani rumors tracker: Latest news, updates on free agent's MLB future (Sporting News, 2023-11-27T21:20:11+00:00)
The Hot Stove dominoes have started to fall, but everyone who loves baseball — fans, players, coaches, front-office types and everyone else — is waiting for
free agent Shohei Ohtani’s decision. Where will the global superstar sign his next contract?

He’s played his entire six-year MLB career with the Angels, but his teams haven’t even sniffed the postseason and Ohtani’s made his desire to win crystal clear,
so he won’t be back. Will he chase every dollar possible, going solely by the highest offer? That seems unlikely, too. Remember, Ohtani wants to win.

Lots of teams can meet Ohtani in that middle ground, offering both lots of money — he will absolutely sign the largest contract in baseball history — and lots
of chances to compete for a World Series title (or two or three). It’s a long list.

MORE: Ranking 15 possible destinations for Shoehei Ohtani

So, the baseball world waits for news.
</item 21>

<item 22>
Bryce Harper 'Atta Boy' controversy, explained: Why Orlando Arcia's comments led to backlash, Alanna Rizzo rant (Sporting News, 2023-10-13T21:58:11+00:00)
"Thanks to all the reporters, journos, baseball twitter weirdos, acquaintances and friends who had my back over the last 48 hours," Mintz wrote. "And also, of
course, the BBWAA. Community feels good, humbled to be a part of this one. Now, let's enjoy some ball."
</item 22>

<item 23>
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
</item 23>

<item 24>
MLB Winter Meetings tracker: Live updates on news, rumors, signings and trades for 2023 free agency (Sporting News, 2023-12-03T23:24:00+00:00)
Kelenic, 24, is the headliner of the deal as a former No. 6 overall pick in the 2018 MLB Draft and top five-ranked prospect in 2021. The 24-year-old has not
found any consistency in his MLB career thus far, hitting .206 with a .656 OPS through three tumultuous seasons. He has 32 home runs, 109 RBI and 24 stolen
bases in 974 plate appearances.

Gonzales, 31, is also a decent rotation arm with 65 wins, 665 strikeouts and a 4.14 ERA over 893.0 innings pitched in his nine-year career.

Giants emerging as possible frontrunners for Yoshinobu Yamamoto

Date: Sunday, Dec.
</item 24>

<item 25>
MLB Betting Sites & Apps - The Best Baseball Sportsbooks 2023 (Sporting News, 2023-10-24T22:32:27+00:00)
These allow bettors to engage with games beyond simple outcomes. For those looking at the bigger picture, DraftKings provides futures bets. Fans can bet on
potential division victors or take a shot at predicting the next World Series champion.

See more:

FanDuel Sportsbook

FanDuel stands out as a top destination for MLB enthusiasts looking to bet daily. It offers the staple bets such as run lines, where you can bet on the margin
of victory, and totals, predicting the combined score of both teams.

FanDuel also has dozens of player props, allowing bettors to focus on individual performances, predicting stats like hits, home runs, or strikeouts.
Additionally, FanDuel presents an array of game props and futures bets, letting fans speculate on longer-term outcomes such as division champions or MVP
candidates.

See more:

BetMGM Sportsbook

BetMGM provides MLB aficionados with an expansive betting portfolio.
</item 25>

<item 26>
How Did the Houston Astros Cheat in 2017? Everything to Know About a Dark Moment in MLB History (Essentially Sports, 2023-10-22T21:30:14+00:00)
Indeed, who would refuse such an offer?

Of course, not everyone had been comfortable with what the Astros were doing behind the scenes, like Mike Fiers. Of that original team, four are still in
Houston – Jose Altuve, Alex Bregman, Lance McCullers Jr., and Justin Verlander. What makes fans ponder their extreme methods is how genuinely skilled each is.
Yet they participated, willingly or unwillingly, in the biggest baseball scandal in recent years.

Is the Inquiry Still On?

After the Jan. 13, 2020 declaration, not much came from Manfred. Other than suspending the front office, MLB fined the Astros $5 million, the maximum amount,
and made them forfeit first and second-round draft picks. For better or for worse, the inquiry is over.

How Did the MLB World See This Entire Case?

Needless to say, cheating is never taken in a positive light.
</item 26>

<item 27>
MLB free agency tracker: Live updates on news, rumors, signings and trades after 2023 Winter Meetings (Sporting News, 2023-12-23T23:54:00+00:00)
10.

Yamamoto is the biggest fish on the free-agent market right now, and he's being pursued by a handful of big-market teams including the Yankees and Dodgers. The
Giants have missed out on some of the most prominent free agents over the last two offseasons, so there might be incentive to make Yamamoto a massive offer to
try and stay relevant in the NL West after the Dodgers' Ohtani signing.

MORE: What to know about Japanese ace Yoshinobu Yamamoto as he moves to MLB

Royals agree to 1-year deal with reliever Will Smith

Date: Sunday, Dec. 10

Source: Jeff Passan, ESPN

The Royals have agreed to a 1-year, $5 million contract with reliever Will Smith, who spent this past season with the Rangers.

Smith has won the World Series in each of the last three seasons, but Kansas City's expectations in 2024 don't quite extend to a championship.
</item 27>

<item 28>
NFL awards odds: Six longshots bettors should consider for MVP, OPOY, DPOY and more (Sporting News, 2023-12-05T20:45:25+00:00)
Not only has he produced at a high level, but his play has been instrumental in the Vikings turning things around after a 1-4 start.

He may not have the name recognition that Parsons, Garrett and Watt have, but he has played as well, if not better, this season. If he can continue to produce,
he at least deserves to be in the conversation, if not win.

Coach of the Year

Current favorite: Dan Campbell +200 (via DraftKings)

Longshot: Sean Payton +2200 (via DraftKings)

Campbell has done a tremendous job with the Lions, but it is fair to wonder if he's the betting favorite because of how well he has done his job this season or
over the last two. This year, the team benefited from the groundwork laid last season.

If there were a reward for the best coach over two seasons, he would deserve it. As for this season, not so much.
</item 28>

<item 29>
49ers cap space 2024: Why Chase Young trade may not be a pure rental for San Francisco (Sporting News, 2023-10-31T22:22:43+00:00)
Below is the full list of 49ers free agents for the 2024 offseason.

Brandon Allen, QB

Oren Burks, LB

Sam Darnold, QB

Ross Dwelley, TE

Jon Feliciano, C

Clelin Ferrell, EDGE

Demetrius Flanagan-Fowles, LB

Tashaun Gipson, S

Kevin Givens, DT

Jauan Jennings, WR

Javon Kinlaw, DT

Ray-Ray McCloud, WR

Terrance Mitchell, CB

Matt Pryor, OT

Charlie Woerner, TE

Chase Young, EDGE

So, while the 49ers will have some key role players like Sam Darnold, Jauan Jennings and Oren Burks set to get new deals, the team's free-agent class is short
on high-end talent. That will make it easier for them to focus on keeping Young if they so desire.
</item 29>

<item 30>
MLB Betting Sites & Apps - The Best Baseball Sportsbooks 2023 (Sporting News, 2023-10-24T22:32:27+00:00)
This bet can be a fun way to keep tabs on certain players throughout the entire season. Home run leader: Which player do you think will crank out the most
homers during the regular season?

Which player do you think will crank out the most homers during the regular season? Regular-season win totals: Make an over/under wager on a team based on the
number of wins a sportsbook sets for them. Do you think your team will finish over that predicted win total, or will they come in under it?

Every sportsbook offers its own selection of futures and props bets, so shop around to find the sportsbooks that best fit your needs.

How to find the best MLB lines

It stands to reason that bettors always seek the most favorable MLB odds. “Line shopping” involves researching several different sportsbooks to compare odds.

This might involve using an odds feed, like the ones you’ll find here, or by comparing the odds on multiple online sportsbooks or MLB betting apps.
</item 30>

<item 31>
Shohei Ohtani rumors tracker: Latest news, updates on Dodgers, Cubs & more as free agency short list emerges (Sporting News, 2023-12-01T22:05:46+00:00)
All eyes since the start of the offseason have been on Shohei Ohtani. And for the most part, there hasn't been much to see.

The two-way phenom is the most sought-after free agent in MLB history, with his combination of talent and marketability making him a franchise-changing player.

And the bidding for Ohtani could be winding down soon. Multiple reports have indicated Ohtani could sign at some point during the winter meetings, which are
scheduled to take place from Dec. 3 through Dec. 6.

Many of the top teams are expected to be in the mix for Ohtani. The Dodgers and Cubs are among the top teams expected to be aiming to sign the two-time AL MVP,
and plenty of others should continue to compete through the end to land him.

Here's the latest on Ohtani's free agency pursuits.
</item 31>

<item 32>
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
</item 32>

<item 33>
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
</item 33>

<item 34>
Golden State's draft misses are starting to add up (Yardbarker, 2023-11-29T20:41:32+00:00)
Available big names like Zach LaVine might not make a ton of sense given his age and contract, but everything from All-Star acquisitions to trading for helpful
role players should be on the table. If the Warriors decide to reorient the roster around Curry between now and February’s trade deadline, new GM Mike Dunleavy
Jr. would be tasked with rebuilding a jet mid-flight.

Whether it’s before the trade deadline or next summer, it feels like something is bound to change in Golden State. The draft picks haven’t panned out and
Curry’s supporting cast is showing its age, but finding solutions in the middle is easier said than done.
</item 34>

<item 35>
MLB free agency tracker: Live updates on news, rumors, signings and trades after 2023 Winter Meetings (Sporting News, 2023-12-23T23:54:00+00:00)
Follow along below for the latest news.

MLB free agency tracker, live updates

Padres ink five-year deal with NPB star Matsui

Date: Saturday, Dec. 23

Source: ESPN's Jeff Passan

Another Japanese star is headed to the Sunshine State. Star reliever Yuki Matsui inked a five-year, $28 million deal to join the Friars on Saturday. Matsui was
one of NPB's best arms out the pen, starring for Tohoku Rakuten Golden Eagles for nearly a decade. He tallied up 236 saves over the course of his career,
posting a 2.40 ERA in 659.2 innings of work. The contract features opt-out clauses in Years 4 and 5, offering San Diego an out if Matsui deals with elbow
trouble.

Dodgers sign Yamamoto to $325 million contract

Date: Tuesday, Dec.
</item 35>

<item 36>
Top 25 MLB offseason trade candidates (Yardbarker, 2023-11-13T23:16:32+00:00)
If the Sox are prepared to move on, another team could look to buy low.

He’ll make a $13M salary next year, the final guaranteed season of his contract. He’s guaranteed a $3M buyout on a $16.5M club option for 2025 and the deal
contains an $18.5M team option for the ’26 campaign.

13. Max Kepler, RF, Twins

14. Jorge Polanco , 2B, Twins

Minnesota president of baseball operations Derek Falvey has confirmed the team is paring back payroll. The Athletic’s Dan Hayes reported the organization could
end in the $125M-140M range. At the moment, they have around $120M in projected spending.

The Twins have a few ways to clear room. Trading either Kepler or Polanco would accomplish that. The former is making $10M, while the latter is playing on a
$10.5M deal.
</item 36>

<item 37>
NBA Prop Bets - Best Team and Player Props 2023/24 Season (Sporting News, 2023-10-02T23:49:35+00:00)
Pay attention to player and team news: Oddsmakers use various information to develop their lines for games and players, and you should, too. Keep tabs on player
news and injuries, when top players are being rested, how they performed in recent games, and more. You can find value in player and team props by gathering
information from multiple sources and tracking how players and their teammates perform. For example, if one of the starting guards is questionable for a game,
you might want to consider the other guard for increased points or assists since they’ll likely handle a heavier load.

Keep an eye on usage and minutes: Even slight increases to a player’s average minutes can make a difference when betting player props, especially later in the
season when aging veteran players tend to rest more. Keep yourself informed on usage and minutes trends for the players you’re considering betting on, and use
them to your advantage.
</item 37>

<item 38>
Yankees Gear Up for 2024 Season After Horrendous Year, But Could Letting This Star Go Spell Another Big Mistake? (Essentially Sports, 2023-10-10T22:30:19+00:00)
The performance from Gleyber has been crucial in a season filled with injuries on both fronts. But the Yankees are not favoring his services for the upcoming
season. There are two reasons behind the interest of the Miami Marlins and the push for lower spending. As mlbtraderumors.com suggests, Torres is expected to
earn $15.3 million next year; his trade could save the Yankees some money. The Marlins have been interested in him for a long time, and the Pinstripes can have
a good deal for the outfielder. Considering the advantages, this appears promising. However, is it a worthwhile endeavor? Should the New York Yankees Trade
Gleyber Torres Ahead of the New Season? Nothing has worked well for the New York Yankees this season. They had their worst finish in seven years, even after
having all the resources. The Yankees are seeking a shift in their strategy, which has exceeded their initial expectations.
</item 38>

<item 39>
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
</item 39>

<item 40>
Which M.L.B. Playoff Team Has the Most Daunting Home Field? We Ranked Them. (The New York Times, 2023-10-08T21:56:00+00:00)
The Max Fried-Jorge Soler game in 2021 happened in Houston. The iconic moment at Truist Park could be Eddie Rosario’s dazzling catch at the wall in Game 4 of
the 2021 World Series, but the most memorable — even though it didn’t lead to a championship — might be rookie Ronald Acuna Jr. hitting a grand slam off Walker
Buhler in Game 3 of the 2018 NLDS, which happened to be the first postseason game ever played at the ballpark.

Our take: Obviously, there are issues bigger than baseball to deal with here. The war chant and Tomahawk Chop are offensive and problematic, but we’re not going
to resolve that issue in the next four weeks. In fact, it’s all about to come front and center — again — as the best team in baseball opens its postseason with
a roster that would be plenty intimidating in a Little League park with metal bleachers.
</item 40>

<item 41>
Top 25 MLB offseason trade candidates (Yardbarker, 2023-11-13T23:16:32+00:00)
A $10M per year backup catcher is a luxury for a team trying to trim salary.

Minnesota likely wouldn’t be able to offload the entire deal, but they could try to shed around half the money or take on a smaller contract in return.

Vázquez’s year wasn’t much worse than a season that got Omar Narváez two years and $15M last winter, while Tucker Barnhart secured a two-year, $6.5M guarantee
despite a much lesser offensive track record.

24. Luis Robert Jr., CF, White Sox

Robert has the most trade value of any player on this list. He may also be the least likely to move. Last week, Getz called him a franchise building block and
noted he had no plans to proactively shop Robert even as he left open the possibility of listening to offers on anyone.

It’s not hard to understand why. Robert’s an elite defensive center fielder who connected on 38 home runs while hitting .264/.315/.542.
</item 41>

<item 42>
Amidst Managerial Shake-Ups, These 5 MLB Teams Are Looking for a New Leader: Who Are the Top Candidates? (Essentially Sports, 2023-10-30T22:30:39+00:00)
With that, one has to wait and watch who serves as the best fit.

ADVERTISEMENT Article continues below this ad

With the facts broken down, it is a matter of time that the teams narrow down their best options. MLB world will welcome 2024 with high expectations. With new
management, the fans expect teams to come back with great vigor and ferocity.

Watch This Story: Every MLB Team That Has Never Won a World Series
</item 42>

<item 43>
Top 25 MLB offseason trade candidates (Yardbarker, 2023-11-13T23:16:32+00:00)
It also makes him less likely to be traded this offseason.

First-year GM Chris Getz has suggested no one on the roster is truly untouchable, an understandable approach for a team that just lost 101 games. Neither owner
Jerry Reinsdorf nor Getz has called this a rebuild, though.

Any slim hopes the White Sox may have of competing in 2024 would be dashed by trading Cease, the only above-average starting pitcher on the roster.

7. Alex Verdugo, RF, Red Sox

Verdugo’s name has been floated in trade rumors for a few seasons. The Red Sox have held onto him thus far. They have a new baseball operations leader in Craig
Breslow, who has acknowledged the team has gotten early calls on the left-handed hitting outfielder.

Jarren Duran and Masataka Yoshida also hit from the left side. Dealing Verdugo could free some at-bats for a right-handed addition while perhaps bringing in
immediate help for the pitching staff or at second base.
</item 43>

<item 44>
MLB Betting Sites & Apps - The Best Baseball Sportsbooks 2023 (Sporting News, 2023-10-24T22:32:27+00:00)
Today, placing Major League Baseball bets online is easier than ever. This guide will look at the best MLB betting sites and how to sign up for a new betting
account.

All major MLB betting sites and apps post daily MLB odds, ranging from game lines to player props to futures bets. Fans can engross themselves in the season by
betting on individual games, player performance, or season-long results.

You can choose from multiple sportsbooks and apps to bet on MLB games. You’ll have to create a new account at each, but you’ll also qualify for new-customer
bonuses and promotions, so exploring your options and finding the best deal is worth the effort.

Best MLB betting sites and apps

Below, we break down our four favorite MLB betting sites and apps.

DraftKings Sportsbook

DraftKings, a premier sportsbook platform, boasts an extensive array of Major League Baseball betting options for novice and seasoned bettors. Their MLB odds
include intriguing player and game prop bets, such as predicting the First Inning Winner or First Team to Score.
</item 44>

<item 45>
Amidst Managerial Shake-Ups, These 5 MLB Teams Are Looking for a New Leader: Who Are the Top Candidates? (Essentially Sports, 2023-10-30T22:30:39+00:00)
It is clear that the Guardians are not keen on getting someone from within MLB; they are open to outside hires as well. As long as the new candidate can follow
Terry’s principles.

One applicant slated for an interview was Craig Albernaz. He is the catching and bullpen coach for the San Francisco Giants, according to Paul Hoynes of
Cleveland.com. Despite lacking Major League managerial experience, the 40-year-old has led two championship-winning Tampa Bay Rays teams. Another likely
candidate could be Carlos Mendoza, who is the bench coach for the New York Yankees. Though he too lacks managerial experience in MLB, the 43-year-old is
familiar with the Yankees system, suiting well for Cleveland.

Speaking Of NY, The New York Mets Are On The Lookout

In his first season as manager, Buck Showalter guided the Mets to a 101-61 record. With that, he earned him the 2022 NL Manager of the Year Award.
</item 45>

<item 46>
M.L.B. Superstar Shohei Ohtani to Sign $700 Million Deal With Dodgers (The New York Times, 2023-12-09T22:04:02+00:00)
Dodgers officials declined comment when asked if Ohtani had taken a physical, the final step before a deal can become official.

Significant questions linger about Ohtani’s future. He will not pitch in 2024 as he recovers from a September operation to repair his right elbow’s ulnar
collateral ligament. He underwent Tommy John surgery in 2018. Neither Ohtani, who has not taken questions from reporters since August, nor his agent, Nez
Balelo, nor the Angels have disclosed the exact nature of the second surgery, but the Los Angeles Times has reported it was a second Tommy John procedure.

Balelo has stressed that Ohtani remains committed to both pitching and hitting in the future. “Shohei loves to pitch,” Balelo told reporters in September.
Ohtani will attempt to return to the mound in 2025. His camp has not revealed at what point Ohtani would consider giving up his dual career and focusing on
learning a different position.
</item 46>

<item 47>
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
</item 47>

<item 48>
Top 25 MLB offseason trade candidates (Yardbarker, 2023-11-13T23:16:32+00:00)
The right-hander pitched to a 5.87 ERA over 19 big league outings. His walks more than doubled while his strikeouts fell from 22.9% to a modest 19% clip.

He lost his spot in the Toronto rotation and was eventually demoted to the minors. Manoah never pitched in Triple-A and received an injection in his throwing
shoulder at the end of the season.

How will the Jays proceed after that disastrous year? General manager Ross Atkins said last week the team would give him “a strong leg up” on the No. 5 spot in
the rotation. The Jays aren’t broadcasting a desire to trade him, although they wouldn’t be doing themselves any favors if they declared they were ready to move
on.

Dealing Manoah to bring in a lower upside but higher floor pitcher wouldn’t be a surprise with the Jays firmly in win-now mode. The former first-round pick is
controllable for four more seasons and won’t reach arbitration until next winter.

20.
</item 48>

<item 49>
Top 25 MLB offseason trade candidates (Yardbarker, 2023-11-13T23:16:32+00:00)
Davis, Mike Yastrzemski

Guardians: Josh Naylor, Cal Quantrill

Mariners: Ty France

Marlins: Josh Bell

Mets: Jeff McNeil

Nationals: Hunter Harvey, Lane Thomas

Orioles: Anthony Santander

Padres: Scott Barlow

Phillies: Nick Castellanos

Rays: Manuel Margot, Harold Ramírez

Red Sox: Kenley Jansen, Chris Martin, Nick Pivetta

Rockies: Brendan Rodgers

Royals: Salvador Perez

Tigers: Spencer Turnbull

Twins: Kyle Farmer
</item 49>

<item 50>
Which M.L.B. Playoff Team Has the Most Daunting Home Field? We Ranked Them. (The New York Times, 2023-10-08T21:56:00+00:00)
One of those 10,000 Rakes definitely belongs to Royce Lewis. 💪 pic.twitter.com/3gRJp2i8eb — MLB (@MLB) October 3, 2023

Our take: We have only a small sample of postseason games at Target Field, but, boy, Twins fans can make some noise. After Game 1 against Toronto, Twins manager
Rocco Baldelli said, “I thought the place was going to split open and melt, honestly. It was out of this universe out there on the field. The fans took over the
game. They helped us win today.” The next day, they did it again.

Advertisement

Early in Game 2, Correa told Sonny Gray that, because of the crowd noise, Jays baserunners couldn’t hear their third-base coach screaming, “BACK!” So, with
Guerrero on second and a full count to Bo Bichette, they executed a perfect timing pick.
</item 50>

<item 51>
Top 25 MLB offseason trade candidates (Yardbarker, 2023-11-13T23:16:32+00:00)
Bieber, one year from free agency with a projected $12.2M salary, could be next.

Cleveland has the likes of Tanner Bibee, Gavin Williams, Logan Allen, Triston McKenzie and Cal Quantrill (himself a potential trade candidate) as rotation
options. While Bieber is no longer a Cy Young caliber pitcher, he turned in a 3.80 ERA with a below-average but serviceable 20.1% strikeout rate over 21 starts
this past season.

Bieber lost a good chunk of the second half to elbow inflammation but returned to make two appearances in late September.

5. Tyler Glasnow, SP, Rays

The Rays signed Glasnow to an extension in August 2022 when he was completing his rehab from Tommy John surgery. The big right-hander is set to make $25M next
season, the largest single-year salary in franchise history.

That naturally leads to questions about whether the Rays are prepared to meet that figure, particularly in an offseason where they have a loaded arbitration
class.
</item 51>

<item 52>
Yankees Gear Up for 2024 Season After Horrendous Year, But Could Letting This Star Go Spell Another Big Mistake? (Essentially Sports, 2023-10-10T22:30:19+00:00)
The baseball season for the New York teams didn’t turn out to be their most successful one. Both the New York Mets and the New York Yankees failed to make it to
the playoffs and came under scrutiny as the highest spenders in the league. But the level of accounting has come higher for the 27-time winners because of the
highest expectations. The management has comprehended the situation and is actively seeking to make changes for the 2024 season. Be it trimming the squad and
releasing a few players, including superstar Gleyber Torres, they look to bring about changes. But given that they are already short on options, it brings up
the question: Is the move justified?

America’s Favorite Video Today

Although it was a decent season for the second baseman, the lack of consistency brought Torres under scrutiny for changes for the upcoming season. Also, given
he is currently in arbitration with the Yankees, it adds to his trade chances.
</item 52>

<item 53>
MLB Winter Meetings tracker: Live updates on news, rumors, signings and trades for 2023 free agency (Sporting News, 2023-12-03T23:24:00+00:00)
Yates, who will be 37 when the season begins, is headed to the Rangers on a one-year deal, per Rosenthal. The right-hander, an All-Star closer for the Padres in
2019, posted a 3.28 ERA in 61 appearances for the Braves in 2023.

Devenski, 33, has agreed to a new one-year deal with the Rays that includes a club option for 2025, according to Passan. Devenski began 2023 with the Angels but
was released in late August and signed with Tampa Bay. He posted a 5.08 ERA in 29 games for the Angels and dropped three full runs off that number in nine games
with the Rays.

Dave Roberts says Dodgers met with Ohtani

Date: Tuesday, Dec. 5

Source: Alden Gonzalez, ESPN

Dodgers manager Dave Roberts told reporters Tuesday that the team met with Ohtani for 2-3 hours over the weekend.
</item 53>

<item 54>
M.L.B. Superstar Shohei Ohtani to Sign $700 Million Deal With Dodgers (The New York Times, 2023-12-09T22:04:02+00:00)
(Photo: Michael Owens / Getty Images)

Ohtani is committed to being a starting pitcher. If he cannot stay healthy enough for that role, he could aid his new team as a reliever. He closed the final
game of the World Baseball Classic, securing the crown for Japan by striking out Trout. His four-seam fastball averaged nearly 97 mph in 2023; the velocity of
the pitch figures to improve in short bursts.

Advertisement

Even if Ohtani never pitches again, his value as a hitter is immense. In 1920, his first season exclusively as a hitter, Ruth led the American League in homers,
on-base percentage and slugging percentage. In 2023, while still making 23 starts with a 3.14 ERA, Ohtani led the American League in the same three categories
as Ruth. He swatted 44 homers with a career-best 1.066 OPS. He did this while making starts and dealing with a torn ligament in his elbow.
</item 54>

<item 55>
Shohei Ohtani rumors tracker: Latest news, updates on Dodgers, Cubs & more as free agency short list emerges (Sporting News, 2023-12-01T22:05:46+00:00)
4

Source: Ken Rosenthal, The Athletic

While one report earlier Monday indicated Ohtani isn't expected to sign before the end of the Winter Meetings, the process seems to be moving along.

The Athletic's Ken Rosenthal reports Ohtani is "believed" to have met with the Blue Jays at the team's complex in Florida on Monday, far away from the meetings
in Nashville. The Blue Jays have been pursuing Ohtani and Juan Soto in hopes of striking a deal for one of the two stars.

Braves are reportedly 'engaged' with Ohtani's camp

Date: Dec. 4

Source: Jon Morosi, MLB Network

It's not surprising that any and all teams should be interested in Ohtani's services, but imagine the Braves landing the superstar? According to MLB Network's
Jon Morosi, the Braves are "engaged" in talks with Ohtani's camp.
</item 55>

<item 56>
MLB Winter Meetings tracker: Live updates on news, rumors, signings and trades for 2023 free agency (Sporting News, 2023-12-03T23:24:00+00:00)
His KBO team, Kiwoom Heroes, announced the 25-year-old will be posted Monday, so his 30-day negotiating window with MLB teams begins Tuesday at 8 a.m. ET.

Lee was hampered by injury in 2023 but slashed .349/.421/.575 in 2022 with 36 doubles, 10 triples and a career-best 23 home runs. He has a .340 career average
in seven KBO seasons and has mostly played center field in recent years.

Braves land Jarred Kelenic, Marco Gonzales from Mariners

Date: Sunday, Dec. 3

Source: Ryan Divish, Seattle Times

The Braves have made a splash.

Atlanta has traded its No. 7-ranked prospect, RHP Cole Phillips, and RHP Jackson Kowar to the Mariners in exchange for OF Jarred Kelenic, LHP Marco Gonzales, 1B
Evan White and cash.
</item 56>

<item 57>
Is the Coverage on Taylor Swift and Travis Kelce’s Romance Nothing but Hype or a Pivotal Shift in NFL’s Century-Old Game Plan Towards Global Recognition?
(Essentially Sports, 2023-10-25T21:30:41+00:00)
However, the NFL does not just want to stop at $18 billion. It wants to become a $27 billion league in 4 years. But it must address a few skeletons in its
closet before reaching that goal.

If you were around in the 1970s (that would make you at least 50 years old today), you would know that the NBA did not have the mass appeal that it enjoys now.
With average game attendance hovering around 8,000 a game, it was one of the darkest periods of the basketball league. Drug abuse, brawls on the hardwood court
that sometimes spilled over onto coaches and players – it wasn’t a pretty sight. As reported in the Washington Post, even though there are no reliable figures
on cocaine use by players, “estimates by people in the game range from 40 percent to 75 percent.”
</item 57>

<item 58>
MLB free agency tracker: Live updates on news, rumors, signings and trades after 2023 Winter Meetings (Sporting News, 2023-12-23T23:54:00+00:00)
Bellinger would be returning to the Cubs, the team with which he rebuilt his value after a down year with the Dodgers. If he signed with the Blue Jays, he'd be
bringing the powerful left-handed bat the team sought when it pursued Ohtani.

Dodgers send stars to meet with Yamamoto

Date: Wednesday, Dec. 13

Source: Fabian Ardaya, The Athletic

The Dodgers added one Japanese star this offseason. They're now looking to add another. Los Angeles reportedly sent Ohtani, Mookie Betts, Freddie Freeman and
Will Smith to meet with Yamamoto, trying to convince the standout starting pitcher to join the National League superpower.

Signing Yamamoto would be a major boost for the Dodgers, who still have a need at starting pitcher.

Rays-Dodgers working on a Tyler Glasnow trade

Date: Wednesday, Dec.
</item 58>

<item 59>
World Series 2023 live score: Rangers vs. Diamondbacks updates, highlights, results from Game 3 (Sporting News, 2023-10-30T22:00:02+00:00)
He got both Lourdes Gurriel Jr. and Alek Thomas to strike out swinging, leaving Tommy Pham stranded on second.

10:03 p.m.: Bottom of 7th — Christian Walker grounded out to second to start the inning but Tommy Pham injected some life in the Diamondbacks' crowd with a
double to deep center. Lourdes Gurriel Jr. is coming to the plate with Alek Thomas on deck.

10:00 p.m.: Bottom of 7th — Jon Gray was rolling, but Bruce Bochy will elect to turn to RHP Josh Sborz for the bottom of the 7th. Gray was fantastic in a
surprise relief appearance, delivering three scoreless innings with three K's and just one hit allowed.

9:58 p.m.: Top of 7th — Kyle Nelson sends the Rangers down in order. Nathaniel Lowe took him deep to the warning track but Lourdes Gurriel Jr.
</item 59>

<item 60>
Top 25 MLB offseason trade candidates (Yardbarker, 2023-11-13T23:16:32+00:00)
The price would only be higher now that he’s a year and a half closer to free agency.

In the absence of an extension or a definitive declaration that Soto is off the trade market, speculation will linger. Alden González of ESPN wrote last week
that many throughout the industry believe the three-time All-Star will be available.

2. Corbin Burnes, SP, Brewers

3. Willy Adames, SS, Brewers

Burnes and Adames are tied together with good reason. They’re each one year from the open market and projected for a noteworthy arbitration salary — $15.1M for
Burnes, $12.4M for Adames. Milwaukee is reportedly open to offers on the majority of the roster.

A former Cy Young winner, Burnes may be the best pitcher available in trade. The right-hander posted a sub-3.00 ERA each season from 2020-22.
</item 60>

<item 61>
MLB Winter Meetings tracker: Live updates on news, rumors, signings and trades for 2023 free agency (Sporting News, 2023-12-03T23:24:00+00:00)
NY Post's Jon Heyman reported Miami is at least believed to be listening to trade packages for its young starters, including Jesus Luzardo, Braxton Garrett and
Edward Cabrera, among others.

Alex Verdugo 'expected' to stay with Yankees despite potential Juan Soto trade

Date: Wednesday, Dec. 6

Source: Jon Morosi, MLB Network

The Yankees acquired Alex Verdugo yesterday from the Red Sox. With the team's reported interest in Juan Soto, there was some speculation that Verdugo could be
flipped to the Padres, however, MLB Network's Jon Morosi reported that New York is "expected" to keep the outfielder rather than include him in a deal with San
Diego.

Juan Soto trade to Yankees 'is likely'

Date: Wednesday, Dec. 6

Source: Jack Curry, YES and Brandon Tierney, WFAN

New York landed Alex Verdugo last night in a deal with the Red Sox.
</item 61>

<item 62>
NASCAR Might Have Just Saved Themselves With the $7.7 Billion Media Rights Deal (Essentially Sports, 2023-12-01T20:55:57+00:00)
Is the new media rights deal a game-changer for NASCAR?

ADVERTISEMENT Article continues below this ad

Just a couple of days back, NASCAR finalized a $7.7 billion deal with Fox Sports, NBC, Amazon, and Warner Bros. Discovery. With such a lucrative deal securing
seven years of revenue, surely it seems like a lot of money. But is that really the case?

NASCAR secured almost a 40% increase over their current media rights deal yet there’s something that doesn’t fit perfectly. Sports Business Journal journalist
Adam Stern recently cleared a few things out when he attended the Dirty Mo Live podcast. With the Cup Series already facing a 5% drop in viewership this year,
Stern discussed how the new deal could impact the ratings.

At first, the renowned journalist explained how the sanctioning body would have loved to stay with Fox Sports and NBC. However, given that it would have most
likely resulted in less money, NASCAR opted to explore other options.
</item 62>

<item 63>
Amidst Managerial Shake-Ups, These 5 MLB Teams Are Looking for a New Leader: Who Are the Top Candidates? (Essentially Sports, 2023-10-30T22:30:39+00:00)
This newest president of baseball operations for the Mets is a former Brewer himself.

The Fifth Team In The List Is San Diego Padres

Bob Melvin was said to be returning to the Padres as manager, despite the team’s 82-80 record and 2023 postseason absence. But in a turn of events, the San
Francisco Giants hired Melvin when San Diego gave permission to interview him for SanFran’s managerial vacancy.

ADVERTISEMENT Article continues below this ad

Now, the Padres’ vacant position is linking to former Cardinals manager Mike Shildt multiple times. Bob Nightengale of USA Today Sports reports that Shildt is
the front-runner to take over. “The Padres will be hiring their sixth manager in just 10 years under (general manager) A. J. Preller. Former St. Louis Cardinals
manager Mike Shildt is the favorite while associate manager Ryan Flaherty is getting strong consideration,” Nightengale said.
</item 63>

<item 64>
Prop Betting - What is a Prop Bet? (Sporting News, 2023-11-06T21:23:22+00:00)
Other prop bets can be focused on the team or even both teams.

See more: Super Bowl prop bets

MLB prop bets

MLB betting sites are no exception when it comes to offering prop bets. Like the other sports, MLB has prop bets focused primarily on individual players and
statistical achievements like home runs, RBI, and strikeouts.

You might bet on an over/under for strikeouts for a starting pitcher in a game or even the number of bases a hitter will reach.

NHL prop bets

NHL betting sites have all of the props you’d expect from one of the major North American sports leagues, such as player assists or a certain player scoring a
goal in a contest.

You will also find bets for shots on goal, team goals in a game, and which team will score first.

MLS prop bets

The demand for Major League Soccer betting has increased as the sport's popularity continues growing nationwide. Prop bets are just one of the many bet types
growing at sportsbooks to keep up with the demand.
</item 64>

<item 65>
Top 25 MLB offseason trade candidates (Yardbarker, 2023-11-13T23:16:32+00:00)
If another team feels he can hold his own at second base or in center field, he becomes far more desirable.

The Cubs have no urgency to trade him. Morel is controllable through 2028 and won’t reach arbitration for at least another season. Yet president of baseball
operations Jed Hoyer has alluded to the possibility of a deal, saying last week that “another team might be able to put him [at second base],” where the Cubs
have Nico Hoerner.

23. Christian Vázquez, C, Twins

Trading Vázquez is another route Minnesota could consider to clear money. The Twins signed the veteran catcher to a three-year, $30M free agent deal last
offseason. He had a tough first season in Minneapolis, limping to a .223/.280/.318 line over 355 plate appearances — albeit with his typical brand of excellent
defense.

Ryan Jeffers easily surpassed him as the No. 1 option on the depth chart. A $10M per year backup catcher is a luxury for a team trying to trim salary.
</item 65>

<item 66>
Bryce Harper 'Atta Boy' controversy, explained: Why Orlando Arcia's comments led to backlash, Alanna Rizzo rant (Sporting News, 2023-10-13T21:58:11+00:00)
She said that reporters abstaining from writing on his comments would be akin to "protecting players from themselves."

She also went on to say that what Arcia said wasn't a slur or hateful, and added the only reason anyone was concerned about it was because "they know it would
motivate Harper to beat [the Braves]. Which implies the Braves do not feel they can handle a motivated Bryce Harper and are willing to suggest that is why they
lost the other day."

"I didn't say something sooner because I thought this was overblown," Janes continued. "And frankly, I thought it wouldn't help. But I am genuinely disgusted by
the way some media members are acting like a reporter was in the wrong for this. He wasn't.

"And if the Braves let this be the story of their series, that's on them. Win and it goes away. Period."
</item 66>

<item 67>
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
</item 67>

<item 68>
MLB Winter Meetings tracker: Live updates on news, rumors, signings and trades for 2023 free agency (Sporting News, 2023-12-03T23:24:00+00:00)
Pirates acquire Marco Gonzales from Braves

Date: Tuesday, Dec. 5

Source: Jeff Passan, ESPN

Gonzales, who was acquired by the Braves in the trade that helped them land Jarred Kelenic on Sunday, is being re-routed to Pittsburgh for cash and a player to
be named later.

Gonzales, 31, is a decent rotation arm with 65 wins, 665 strikeouts and a 4.14 ERA over 893.0 innings pitched in his nine-year career.

Yankees land Alex Verdugo from Red Sox

Date: Tuesday, Dec. 5

Source: Jeff Passan, ESPN

For just the seventh time in the last 50 years (!), the Red Sox and Yankees have agreed to a deal.

Boston will send starting OF Alex Verdugo to New York for RHP Richard Fitts, RHP Greg Weissert and RHP Nicholas Judice.
</item 68>

<item 69>
Bryce Harper 'Atta Boy' controversy, explained: Why Orlando Arcia's comments led to backlash, Alanna Rizzo rant (Sporting News, 2023-10-13T21:58:11+00:00)
When the Phillies beat the Braves in Game 4 to eliminate Atlanta and advance to the NLCS, players in the Philadelphia clubhouse celebrated by repeating, "Atta
boy Harper."

While the comments became a spark for the Phillies, it also became a subject of controversy. Players, including the Blue Jays' Kevin Gausman, decried the
situation as a mistake by Mintz to report the comments, which were said out loud in the locker room rather than said in an interview setting. Others defended
the situation, saying that anything in the clubhouse is open to be reported on.

MORE: Why Arcia's comments motivated Harper after NLDS Game 2

But perhaps the biggest backlash came from MLB Network's Alanna Rizzo, who blasted Mintz on "High Heat" for reporting on the incident. Following a BBWAA
statement, Rizzo both publicly and privately apologized to Mintz for her reaction.

Here's what you need to know about the controversy.
</item 69>

<item 70>
49ers cap space 2024: Why Chase Young trade may not be a pure rental for San Francisco (Sporting News, 2023-10-31T22:22:43+00:00)
9 million Charvarius Ward $17.9 million $12.6 million $17.2 million Javon Hargrave $15.5 million $8.9 million $33.4 million Nick Bosa $14.6 million $1.1 million
$76.5 million Brandon Aiyuk $14.1 million $14.1 million $14.1 million Christian McCaffrey $14.1 million $11.8 million $8.6 million

So, if any of Williams, Armstead, Samuel, Kittle or Warner were to restructure their contracts or if a player like Aiyuk got an extension, that would push some
of the 49ers' cap hits into future years. That could prove a worthwhile move if it allows for the team to keep Young and keep its Super Bowl window open with
the ultra-cheap Brock Purdy at quarterback.

Of course, the team could also release some of its players, like Gregory, to open up space.
</item 70>

<item 71>
Top 25 MLB offseason trade candidates (Yardbarker, 2023-11-13T23:16:32+00:00)
The Padres are scaling back payroll, perhaps as much as $50M. They need multiple starting pitchers and could stand to upgrade at first base and/or designated
hitter.

Trading Soto would allow the Friars to recoup MLB-ready talent while clearing significant spending room for multiple smaller additions. It would also be a
devastating blow to the lineup. Soto overcame a relatively slow start (by his standards) to hit .275/.410/.519 with 35 home runs this year.

The Padres are still motivated to win in the short term. Barring what would be a stunning run at Ohtani, they’re not going to acquire anyone better than Soto.

President of baseball operations A.J. Preller continues to maintain they’ll explore a long-term deal. There’s nothing to suggest an extension is particularly
likely. Soto rejected a $440M offer from the Nationals before he was traded at the 2022 deadline. The price would only be higher now that he’s a year and a half
closer to free agency.
</item 71>

<item 72>
MLB Betting Sites & Apps - The Best Baseball Sportsbooks 2023 (Sporting News, 2023-10-24T22:32:27+00:00)
By doing this research, you’ll find the best odds for the bets you were already planning on making, which means you can maximize your potential return on your
wager.

This can be a time-consuming process, but it also helps you boost your bankroll and give yourself the largest possible profit.

MLB betting rules at online sportsbooks

Every sportsbook has terms and conditions for all bets, MLB included. While those rules may be specific to each sportsbook, there are some general rules that
should apply everywhere.

For example, MLB First 5 Innings bets are usually considered actionable after five innings of play, or 4.5 innings in the case of the home team having the lead.

Another rule many sportsbooks follow for baseball bets is weather-related, such as if a game is suspended due to rain or other weather conditions. These delays
may lead to bets being refunded depending on the circumstances and the specific rules of your sportsbook.

Here are some other rules found at online sportsbooks for MLB betting.

Wagers include extra innings unless specified otherwise.
</item 72>

<item 73>
M.L.B. Superstar Shohei Ohtani to Sign $700 Million Deal With Dodgers (The New York Times, 2023-12-09T22:04:02+00:00)
Since he was a teenager, Ohtani has ignored suggestions that he focus on only one pursuit.

Ohtani demonstrated his potential as the American League Rookie of the Year in 2018, but his two-way hopes were delayed after his first elbow surgery. It was
not until 2021 that the full flower of his ability bloomed. He has won the American League MVP in two of the past three seasons; in the intervening season, he
led all American League pitchers in strikeout rate while hitting 34 home runs with an .875 OPS. To create a comparison for him involves inventions that sound
freakish. “It’s like if Judge went out and was a 20-game winner as well,” former teammate Kole Calhoun said.

Ohtani will not pitch in 2024 after undergoing Tommy John surgery, but his agent stressed he’s committed to returning to the mound. (Photo: Michael Owens /
Getty Images)

Ohtani is committed to being a starting pitcher.
</item 73>

<item 74>
Totals Betting - What is an Over/Under Bet? (Sporting News, 2023-11-01T22:08:31+00:00)
Over/under odds in baseball

Let's look at MLB over/under odds between the New York Yankees and the Boston Red Sox. The bookmaker establishes the over/under total at 8.5 runs for the
combined score of both teams.

A bettor, thinking it'll be an offensively charged game with both teams having their best hitters in the lineup, places an "over" bet. The game wraps up with
the Yankees scoring 5 runs and the Red Sox tallying up 6 runs, resulting in a combined score of 11 runs.

Since 11 exceeds the set total of 8.5, the bettor who wagered on the "over" comes out on top.

Over/under odds in hockey

Let's consider NHL over/under odds between the Toronto Maple Leafs and the Montreal Canadiens.

The bookmaker sets the over/under total at 5.5 goals for the combined score of both teams. A bettor, anticipating a game dominated by goalkeepers and defense,
places an "under" bet.
</item 74>

<item 75>
Shohei Ohtani rumors tracker: Latest news, updates on Dodgers, Cubs & more as free agency short list emerges (Sporting News, 2023-12-01T22:05:46+00:00)
Here's the latest on Ohtani's free agency pursuits.

MORE: Projecting Shohei Ohtani's contract in free agency

Shohei Ohtani news: Latest updates, rumors for MLB free agency

Ohtani agrees to 10-year, $700 million deal with Dodgers

Date: Saturday, Dec. 9

Shohei Ohtani announced Saturday that he has agreed to a contract with the Dodgers. It's a colossal 10-year, $700 million deal with "significant deferrals," so
while Los Angeles won't pay him $70 million per year, the franchise will be paying him beyond those 10 seasons.

While rumors connected Ohtani to the Blue Jays on Friday, it's the Dodgers who hand him a record-shattering contract and pair the two-time MVP with two former
MVPs in Mookie Betts and Freddie Freeman.

Ohtani not headed to Toronto, at his home in Southern California

Date: Friday, Dec.
</item 75>

<item 76>
MLB free agency tracker: Live updates on news, rumors, signings and trades after 2023 Winter Meetings (Sporting News, 2023-12-23T23:54:00+00:00)
11

Source: Los Angeles Dodgers

The Dodgers have officially announced their signing of Ohtani, calling him a "once-in-a-generation talent and one of the most exciting professional athletes in
the world."

"Dodger fans, thank you for welcoming me to your team. I can say 100 percent that you, the Dodger organization and I share the same goal - to bring World Series
parades to the streets of Los Angeles," Ohtani said in a statement.

The Los Angeles Dodgers have signed two-time American League Most Valuable Player Shohei Ohtani to a 10-year contract. pic.twitter.com/mggYwgp01i — Los Angeles
Dodgers (@Dodgers) December 12, 2023

Ohtani to defer $680 million of $700 million Dodgers deal

Date: Monday, Dec.
</item 76>

<item 77>
Unraveling Potential Reasons Why the Dodgers May Not Pursue Shohei Ohtani and Mike Trout in Free Agency Despite Their Availability (Essentially Sports,
2023-11-18T21:21:03+00:00)
Yes, Ohtani does have magnificent hitting form as well. However, the team already has hitters like Freeman and Betts, who have scored 211 and 179 hits this
regular season, respectively. Speaking of hitters, why will they still want Trout to join the team despite having better-than-average hitters on the team?

Why will the Dodgers sign an injury-prone Trout?

Mike Trout might have been absent for most of the 2023 season, but his career records boast the story of a legendary hitter who has given more than his salt’s
worth to his current team. He has bagged 1624 hits and 940 RBIs with an 85.2 WAR and .301 BA across his 12-year-long baseball career. Unfortunately, Trout has
become a victim of an injury streak, starting in 2022.
</item 77>

<item 78>
Top 25 MLB offseason trade candidates (Yardbarker, 2023-11-13T23:16:32+00:00)
They’re already light on consistent hitting beyond Aaron Judge. On the surface, trading their second-best hitter seems counterintuitive.

The big question is whether the front office believes Oswald Peraza is capable of stepping into an everyday second base role in 2024. If they feel the
23-year-old is ready, trading Torres to clear spending room while bringing back outfield or pitching help makes sense.

11. Jonathan India, 2B, Reds

The Reds’ infield surplus has fueled trade speculation on India back to the deadline. Cincinnati didn’t seem inclined to make that move midseason, pointing to
India’s role as a clubhouse leader. While that’s certainly still a factor, he didn’t hit well down the stretch and finished the year with a middling
.244/.338/.407 batting line. He’s a well below-average keystone defender.

There’s an argument the Reds are better off relying on an up-the-middle tandem of Matt McLain and either Noelvi Marte or Elly De La Cruz.
</item 78>

<item 79>
Unraveling Potential Reasons Why the Dodgers May Not Pursue Shohei Ohtani and Mike Trout in Free Agency Despite Their Availability (Essentially Sports,
2023-11-18T21:21:03+00:00)
Shohei Ohtani’s predicted $535 million for 11 years (according to a Sports Illustrated segment) will bring the Dodgers down to pay him a good $48.63 million
annually.

The Dodgers already have six players whom they have to pay above $10 million a year: Freddie Freeman ($27 million), Mookie Betts ($25 million), Clayton Kershaw
($20 million), Chris Taylor ($15 million), Max Muncy ($13.5 million), and J.D. Martinez ($10 million). Among the top-paid players, Clayton Kershaw is exiting
the team this season. That, along with a few other player offloads, will free up enough space in the Dodgers payroll to support two $25 million or three $10
million p/a players on their team. Neither Trout nor Ohtani falls within that price range, so keeping both together at the same time would not be a feasible
option for the Dodgers right now.

Pitchers or Hitters?
</item 79>

<item 80>
Bryce Harper 'Atta Boy' controversy, explained: Why Orlando Arcia's comments led to backlash, Alanna Rizzo rant (Sporting News, 2023-10-13T21:58:11+00:00)
Here's what you need to know about the controversy.

Bryce Harper Atta Boy controversy, explained

It all begins with the play. In Game 2, Harper led off the top of the ninth in a one-run game with a walk. J.T. Realmuto flew out to center for the first out,
but on the next play, Nick Castellanos lifted a deep fly into right-center. It appeared it would be extra bases, and if Harper took off, he'd be able to score
the tying run on the play.

The problem for the Phillies was that Harris made a leaping grab up against the wall to rob Castellanos of the hit. Harper had well since rounded second on his
way to third, but the throw from Harris missed both cut-off men by second. Austin Riley, however, ran in and scooped the ball and made an impressive throw to
Matt Olson to nab Harper and end the game.
</item 80>

<item 81>
MLB free agency tracker: Live updates on news, rumors, signings and trades after 2023 Winter Meetings (Sporting News, 2023-12-23T23:54:00+00:00)
The 30-year-old is in the final year of a two-year deal he sinked with the Rays in 2023, and was set to be free agent in 2025.

Jack Flaherty signs with Tigers

Date: Thursday, Dec. 14

Source:ESPN's Jeff Passan

Jack Flaherty has a new home. The right hander is signing a one-year, $14 million deal with the Tigers, according to Passan.

After undergoing shoulder surgery in 2022, Flaherty was traded from the Cardinals to the Orioles last year at the 2023 deadline. In total, he made 27 starts
last year, posting a 4.99 ERA with 148 strikeouts in 144.1 innings.

Yoshinobu Yamamoto meets with Phillies

Date: Thursday, Dec.
</item 81>

<item 82>
MLB free agency tracker: Live updates on news, rumors, signings and trades after 2023 Winter Meetings (Sporting News, 2023-12-23T23:54:00+00:00)
Now, the numbers are in, and the deal is set to be completed.

Per Passan, Glasnow will be signing a five-year, $135 million deal with the Dodgers. Passan reported the deal begins in 2024, and could reach up to $145 million
if the Dodgers pick up a $30 million option at the end of the contract. He also reported that unlike Ohtani's deal, there will be no deferred money.

Tyler Glasnow traded to Dodgers from Rays

Date: Thursday, Dec. 14

Source: ESPN's Jeff Passan

As had been reported for a few days, the deal between the Dodgers and Rays for Tyler Glasnow is coming to fruition. Los Angeles has reportedly acquired the
right-handed starting pitcher, along with outfielder Manuel Margot, for RHP Ryan Pepiot and OF Jonny Deluca.

Glasnow is expected to sign a contract extension with the Dodgers as a result of the trade.
</item 82>

<item 83>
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
</item 83>

<item 84>
Top 25 MLB offseason trade candidates (Yardbarker, 2023-11-13T23:16:32+00:00)
At the same time, he’d net a clearer rotation upgrade if St. Louis were to give him up — likely turning the middle infield over to a combination of Tommy Edman,
Nolan Gorman and Masyn Winn in that scenario.

The 26-year-old hit .284/.365/.422 with 11 homers through 371 plate appearances this past season. A flexor tendon injury pushed him to designated hitter and
eventually required surgery that ended his year a couple months early. He’s expected back for spring training.

If healthy, Donovan brings excellent contact skills and a solid plate approach. He’s a multi-positional defender who can play any of the corners in addition to
second base. Donovan has four years of remaining control and won’t get to arbitration until next offseason.

22. Christopher Morel, DH, Cubs

Morel is likely to be a divisive player around the league. He has huge raw power and connected on 26 home runs while slugging .508 in 107 games for the Cubs.
</item 84>

<item 85>
MLB Betting Sites & Apps - The Best Baseball Sportsbooks 2023 (Sporting News, 2023-10-24T22:32:27+00:00)
You’ll find live betting with top betting sites such as DraftKings, FanDuel, BetMGM, and Caesars.

The key to live betting is using a betting app to make your wagers. Apps allow you to track all of the changes — both on the diamond and in the odds — as they
happen. You won’t find that response time at a brick-and-mortar sportsbook.

Some common MLB in-game betting lines includes:

Next team to score

Run line and moneyline odds

Total runs scored

Winner of the next inning

Player props, such as total hits or strikeouts

Bet on MLB run lines, moneylines, and totals

Three of the most popular bet types for Major League Baseball games are run lines, moneylines, and totals. In case you’re not familiar, let’s explain all three.

A moneyline wager is as straightforward as they come. You’re betting on which team you believe is going to win the game.
</item 85>

<item 86>
Bryce Harper 'Atta Boy' controversy, explained: Why Orlando Arcia's comments led to backlash, Alanna Rizzo rant (Sporting News, 2023-10-13T21:58:11+00:00)
"That's taking away from true reporters and true journalists. Where were you on the random Tuesday in April in Cincinnati when this team was playing in
Cincinnati? Where were you on a rain delay, and you have to sit in the press box for all of this time? It's ridiculous."

"And then some jackoff comes in at the end of the season that gets a credential, God only knows why. And the clubhouse is a sacred space." Alanna Rizzo went off
on Jake Mintz's clubhouse reporting on MLBN's "High Heat" Thursday. pic.twitter.com/6dooqeLPnh — Awful Announcing (@awfulannouncing) October 12, 2023

Rizzo's comments immediately drew heat from the baseball journalism world, including from Janes, who posted a thread defending Mintz. Janes reported that
cameras and recorders were recording, and that Arcia yelled the comments while they were recording and with more than a dozen reporters around.
</item 86>

<item 87>
Top 25 MLB offseason trade candidates (Yardbarker, 2023-11-13T23:16:32+00:00)
His 3.39 mark across 193 2/3 innings this past season wasn’t quite so dominant but is still high-end production.

Burnes struck out just under 26% of opposing hitters. While his lowest mark since his rookie season, that’s still an above-average figure.

Adames is coming off a less impressive year. The 28-year-old hit .217/.310/.407 through 638 trips to the plate. That’s slightly below-average offense, although
he still connected on 24 home runs.

Adames is an excellent defensive shortstop with plus power in an offseason where there are essentially no free agent shortstops of note. Even with a mediocre
on-base percentage, he’d generate plenty of interest.

4. Shane Bieber, SP, Guardians

Develop high-end starting pitching, trade a top starter as they become more expensive, replace him with talented younger arms. The Guardians have trodden this
path with Corey Kluber, Mike Clevinger and Carlos Carrasco.
</item 87>

<item 88>
MLB Winter Meetings tracker: Live updates on news, rumors, signings and trades for 2023 free agency (Sporting News, 2023-12-03T23:24:00+00:00)
3

Source: Susan Slusser, San Francisco Chronicle

The Giants have missed out on big names in the past like Aaron Judge and Carlos Correa, but they are looking to turn that around in 2023 with heavy involvement
and Ohtani, among others. Per San Francisco Chronicle's Susan Slusser, teams believe the Giants "might have an edge" in the pursuit of Japanese ace Yoshinobu
Yamamoto.

Dylan Cease trade market heating up

Date: Sunday, Dec. 3

Source: Jon Morosi, MLB Network

One of the biggest names on the market early is White Sox ace Dylan Cease in trade talks. MLB Network's Jon Morosi reported three teams, the Dodgers, Braves and
Orioles, are among several involved discussing a deal for Cease as the winter meetings begin.

Rays, Mariners talking trades in winter meetings

Date: Sunday, Dec.
</item 88>

<item 89>
World Series 2023 live score: Rangers vs. Diamondbacks updates, highlights, results from Game 3 (Sporting News, 2023-10-30T22:00:02+00:00)
Nathaniel Lowe took him deep to the warning track but Lourdes Gurriel Jr. was there to track it down. Josh Jung grounded out to short and Leody Tavares grounded
out to third.

9:53 p.m.: Top of 7th — LHP Kyle Nelson will enter the game for Miguel Castro with a couple of lefties, Nathaniel Lowe and Josh Jung, coming to the plate to
start the inning.

Sixth inning: Rangers 3, Diamondbacks 0

9:49 p.m.: Bottom of 6th — The Diamondbacks picked up just their third hit of the game on a two-out Ketel Marte single on a line drive off of Marcus Semien's
glove, but they failed to make any noise. Geraldo Perdomo and Corbin Carroll both struck out, and Gabriel Moreno flew out to right to end the inning.

9:42 p.m.
</item 89>

<item 90>
Shohei Ohtani rumors tracker: Latest news, updates on Dodgers, Cubs & more as free agency short list emerges (Sporting News, 2023-12-01T22:05:46+00:00)
Imagine a lineup consisting of Ohtani, Ronald Acuna Jr., Ozzie Albies, Austin Riley and Matt Olson?

Sources: Braves are among the teams still engaged with Shohei Ohtani’s camp, as I reported in this @MLBNetwork segment. @MLB pic.twitter.com/lP4lISzttN — Jon
Morosi (@jonmorosi) December 4, 2023

Ohtani has already received several $500+ million offers

Date: Dec. 3

Source: Jon Heyman, NY Post

It's no surprise the bidding for Ohtani is heating up, with the star expected to sign soon. And New York Post's Jon Heyman reported Ohtani has already received
several deals that have topped $500 million, which could mean he winds up being the first $600 million player in MLB history. He added there are believed to be
five teams in the running for Ohtani.
</item 90>

<item 91>
MLB Betting Sites & Apps - The Best Baseball Sportsbooks 2023 (Sporting News, 2023-10-24T22:32:27+00:00)
Wagers include extra innings unless specified otherwise.

The game must start on the scheduled day (local stadium time) for bets to have action.

The game must go 9 innings or 8½ if the home team is winning for the run line to have action.

On ‘team to score first’ wagers, once a run is scored, the prop will be graded, regardless of how long the game lasts.

Wagers on postseason baseball series are based on the team to win the series, regardless of the number of games involved.

For player props, the player must be in the starting lineup for wagers to have action.

It’s important to read through the rules for baseball betting before placing your MLB bets, and you can find them in the terms and conditions section of your
sportsbook’s website.

Related Pages:
</item 91>

<item 92>
MLB Winter Meetings tracker: Live updates on news, rumors, signings and trades for 2023 free agency (Sporting News, 2023-12-03T23:24:00+00:00)
4

Source: Jon Morosi, MLB Network

It's not surprising that any and all teams should be interested in Ohtani's services, but imagine the Braves landing the superstar? According to MLB Network's
Jon Morosi, the Braves are "engaged" in talks with Ohtani's camp. Imagine a lineup consisting of Ohtani, Ronald Acuna Jr., Ozzie Albies, Austin Riley and Matt
Olson?

Sources: Braves are among the teams still engaged with Shohei Ohtani’s camp, as I reported in this @MLBNetwork segment. @MLB pic.twitter.com/lP4lISzttN — Jon
Morosi (@jonmorosi) December 4, 2023

Korean star Jung Hoo Lee to be posted Monday

Date: Monday, Dec. 4

Source: Jeeho Yoo, Yonhap News

Star Korean outfielder Jung Hoo Lee is set for a move to MLB.
</item 92>

<item 93>
MLB free agency tracker: Live updates on news, rumors, signings and trades after 2023 Winter Meetings (Sporting News, 2023-12-23T23:54:00+00:00)
Instead, the Royals will hope the veteran Smith, who had solid underlying numbers in 2023, can serve as a reliable late-inning arm after both Scott Barlow and
Aroldis Chapman were traded before the deadline this past season.

Shohei Ohtani agrees to mega contract with Dodgers

Date: Saturday, Dec. 9

Source: Shohei Ohtani, Jeff Passan

Two-time MVP Shohei Ohtani announced on Instagram that he is signing with the Los Angeles Dodgers, spurning the Blue Jays and remaining in the city where he
became a sensation with the Angels.

ESPN's Jeff Passan reports Ohtani has agreed to a colossal 10-year, $700 million contract shattering the MLB record for both total value and average annual
value.

Ohtani joins a Dodgers lineup that already features two former MVPs in Mookie Betts and Freddie Freeman, both of whom were NL MVP finalists in 2023.
</item 93>

<item 94>
MLB Betting Sites & Apps - The Best Baseball Sportsbooks 2023 (Sporting News, 2023-10-24T22:32:27+00:00)
Visit the sportsbook’s website via our links. If you haven’t signed up previously, you can claim the best new customer sports betting bonus & promos. While
you’re at the site, download the sportsbook’s betting app for your phone or tablet. Place your bets: You’ll have the option to bet on MLB games either pre-game
or live. You’ll find all of the traditional pre-game bets, like game lines and run totals, and live betting options. Live bets can become more granular, like
the result of the next at-bat.

You’ll have the option to bet on MLB games either pre-game or live. You’ll find all of the traditional pre-game bets, like game lines and run totals, and live
betting options. Live bets can become more granular, like the result of the next at-bat. Keep tabs on odds: Your MLB betting app can help you track shifting
odds and facilitate live betting.
</item 94>

<item 95>
Top 25 MLB offseason trade candidates (Yardbarker, 2023-11-13T23:16:32+00:00)
Kepler will be a free agent after next season; Polanco’s contract has a $12.5M team option for 2025 that comes with a $750K buyout.

They’re each good players. Kepler is a plus defender in right field who hit .260/.332/.484 with 24 homers this year. Polanco was limited to 80 games but ran a
.255/.335/.454 showing. He’s one of the sport’s better offensive second basemen and saw some third base action for Minnesota late in the year.

The Twins have Matt Wallner and Trevor Larnach as left-handed hitting corner outfield options. They’re deeper on the infield, where Willi Castro and Kyle Farmer
(another trade candidate) are possibilities at second/third base behind starters Edouard Julien and Royce Lewis.

Top prospect Brooks Lee, the No. 8 overall pick in 2022, isn’t far from MLB readiness. The Twins could look to move Kepler or Polanco for rotation depth or to
bring in a righty bat to balance the lineup.
</item 95>

<item 96>
MLB Winter Meetings tracker: Live updates on news, rumors, signings and trades for 2023 free agency (Sporting News, 2023-12-03T23:24:00+00:00)
He is sitting on 417 career saves, ranking eighth all-time. He has a chance to vault all the way up to fourth, with Francisco Rodriguez (fourth) at 437 and
Kenley Jansen (420 saves) the only other active reliever ahead of him.

Trent Grisham likely headed to New York in Soto deal

Date: Wednesday, Dec. 6

Source: Joel Sherman, New York Post

The Yankees won't just be getting one outfielder from the Padres; it appears they'll be getting two. The NY Post's Joel Sherman reported Trent Grisham would
also likely be on the move headed to New York. Grisham enjoyed a pair of breakout seasons to start his career in San Diego and has twice earned Gold Gloves
(2020 and 2022), but his offensive production has dwindled, with him batting under .200 in back-to-back seasons.

Juan Soto to Yankees 'close to being finalized'

Date: Wednesday, Dec.
</item 96>

<item 97>
Bryce Harper 'Atta Boy' controversy, explained: Why Orlando Arcia's comments led to backlash, Alanna Rizzo rant (Sporting News, 2023-10-13T21:58:11+00:00)
It had been reported Monday night when the Braves beat the Phillies in Game 2 of the NLDS, ending on a critical base-running play involving Bryce Harper, that
Atlanta shortstop Orlando Arcia taunted about the Phillies' star in the clubhouse after the game.

That report wound up generating plenty of controversy.

Fox Sports' Jake Mintz, one of the two brothers that runs the popular Cespedes Family BBQ account, reported that Arcia had been celebrating after Atlanta's 5-4
win by saying "Atta boy Harper" in the Braves' clubhouse, jeering at the fact that Harper was doubled off on the basepaths after an outstanding catch by Michael
Harris in center field and an impressive relay to get Harper at first to end the game.

The comments wound up coming back to bite the Braves two days later, with Harper homering twice — staring down Arcia after each — as he powered the Phillies to
the 10-2 Game 3 win.
</item 97>

<item 98>
MLB Betting Sites & Apps - The Best Baseball Sportsbooks 2023 (Sporting News, 2023-10-24T22:32:27+00:00)
Some examples of popular MLB futures odds and proposition bets include:

World Series: You can bet on which team you believe will become the next World Series champion. You’ll find World Series futures odds for these nearly as soon
as the previous World Series comes to an end, and they’ll change based on offseason moves, team news, team performance, and more.

You can bet on which team you believe will become the next World Series champion. You’ll find World Series futures odds for these nearly as soon as the previous
World Series comes to an end, and they’ll change based on offseason moves, team news, team performance, and more. MVP: Wager on the player you believe will take
home the Most Valuable Player award for the season. This bet can be a fun way to keep tabs on certain players throughout the entire season.

Wager on the player you believe will take home the Most Valuable Player award for the season. This bet can be a fun way to keep tabs on certain players
throughout the entire season.
</item 98>

<item 99>
World Series 2023 live score: Rangers vs. Diamondbacks updates, highlights, results from Game 4 (Sporting News, 2023-10-31T22:00:04+00:00)
10:20 p.m. — Cody Bradford is into the game to pitch for Texas.

10:17 p.m. — Nelson still gets through the inning unscathed as he preserves what's left of the Diamondbacks bullpen for Game 5.

10:15 p.m. — The first baserunner allowed by Nelson is Josh Jung, who has a three-hit night for the Rangers.

10:09 p.m. — It's just not the Diamondbacks' day (if you couldn't already tell). Gurriel grounds into an inning-ending double play to end that threat.

10:07 p.m. — Walker and Pham put back-to-back singles on the board with one out.

10:01 p.m. — Nelson strikes out Seager, whose World Series MVP case might be hurt by the fact he's hitting under .200 in the series. Onto the bottom of the
sixth.

9:59 p.m.
</item 99>

<item 100>
Yankees Gear Up for 2024 Season After Horrendous Year, But Could Letting This Star Go Spell Another Big Mistake? (Essentially Sports, 2023-10-10T22:30:19+00:00)
It will include the shift of Oswaldo Peraza from third baseman to second. However, Peraza could not do well this season, even after all the positives. His
involvement in unique positions could be a risk for the team.

ADVERTISEMENT Article continues below this ad

Moreover, free agents Whit Merrifield and Adam Frazier have not done well. Given that the Yankees finished second last in total hits and had over 1400
strikeouts, losing a player with the best record in both parameters will not be ideal. Notably, Torres has a 14.6% strikeout rate, with only a handful of
players recording a lower rate. He also covered a lot of bases this season to finish second to Judge. All these factors make him a player that the Yankees
should keep as they look for a change in 2024.

ADVERTISEMENT Article continues below this ad

not in the best shape, losing Torres could haunt the Yankees further.
</item 100>

<item 101>
MLB free agency tracker: Live updates on news, rumors, signings and trades after 2023 Winter Meetings (Sporting News, 2023-12-23T23:54:00+00:00)
While he won't pitch again until 2025, Ohtani's power and on-base ability gives Los Angeles the most dangerous trio of hitters in the sport.

MORE: How Dodgers' 2024 payroll looks after handing out monster deal to Shohei Ohtani

Red Sox swing deal for Cardinals' Tyler O'Neill

Date: Friday, Dec. 8

Source: Jon Heyman, New York Post

Days after trading Alex Verdugo to the Yankees, the Red Sox have acquired OF Tyler O'Neill from the Cardinals in a deal that sends pitching prospects Nick
Robertson and Victor Santos to St. Louis.

O'Neill enjoyed a breakthrough 2021 season with the Cardinals, batting .286 with 34 home runs and a .912 OPS, but he's struggled to recapture that level of
production over the last two seasons and is set to be a free agent after 2024.
</item 101>

<item 102>
MLB free agency tracker: Live updates on news, rumors, signings and trades after 2023 Winter Meetings (Sporting News, 2023-12-23T23:54:00+00:00)
Yamamoto requests meeting with Yankees

Date: Sunday, Dec. 17

Source: Jon Heyman, New York Post

Yamamoto has been making the rounds with MLB teams, and per Heyman, he reportedly asked to meet with the Yankees for a second time. The meeting with New York
comes a day after he met with the Mets at team owner Steve Cohen's Connecticut home.

Lourdes Gurriel Jr. re-signs with Diamondbacks

Date: Sunday, Dec. 17

Source: Ken Rosenthal, The Athletic and ESPN's Jeff Passan

The Diamondbacks acquired Lourdes Gurriel Jr. last offseason in a trade involving Daulton Varsho and Gabriel Moreno. And after helping Arizona get to the World
Series, Gurriel is ready to come back to Arizona. The Athletic's Ken Rosenthal reported Gurriel has re-signed a contract with the Diamondbacks.
</item 102>

<item 103>
MLB Winter Meetings tracker: Live updates on news, rumors, signings and trades for 2023 free agency (Sporting News, 2023-12-03T23:24:00+00:00)
MLB's winter meetings are always a prime time for moves to happen as many of the top executives, players and agents all come together at the same spot.

Last year's winter meetings wound up being explosive. Aaron Judge, Justin Verlander, Trea Turner and Xander Bogaerts all came away with new contracts.

This year's winter meetings could wind up being similarly busy. There is a growing sense Shohei Ohtani could sign during the winter meetings, and a move of that
magnitude could kick off the next wave of moves. There's also a number of top players on the trade market, including star Padres outfielder Juan Soto.

Starting Sunday, Dec. 3, and running through Wednesday, Dec. 6, expect MLB's offseason to really kick into high gear.

WINTER MEETINGS: Shohei Ohtani rumors, Juan Soto trade destination come to forefront

Sporting News will be tracking all the latest news and rumors from the 2023 Winter Meetings.
</item 103>

<item 104>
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
</item 104>

<item 105>
Top 25 MLB offseason trade candidates (Yardbarker, 2023-11-13T23:16:32+00:00)
Kim is slated for an $8M salary and will be due a $2M buyout on a 2025 mutual option at season’s end. He’ll be a free agent next winter.

Grisham has the extra year of control but is the worse player. He draws plenty of walks but has hit below the Mendoza line in two straight seasons. He’s coming
off a .198/.315/.352 line over 555 plate appearances. The appeal is on the other side of the ball.

Grisham is an above-average defensive center fielder, keeping him as a low-end regular even if he’s best suited for the bottom of a lineup. San Diego could kick
Fernando Tatis Jr. over to center field if they dealt Grisham, freeing right field for a bigger offensive threat than Grisham provides.

It’s a similar story with Kim. Dealing him would free Jake Cronenworth to move back to second base, opening first base for a better hitter. It’d be tough to
replace Kim’s overall production, though.
</item 105>

<item 106>
Moneyline Betting - What is the Moneyline and How Does it Work? (Sporting News, 2023-11-01T21:25:48+00:00)
The Heat are the underdogs. If you place a $100 bet on the Heat and they win, your profit would be $130.

Moneyline odds in baseball

MLB moneyline odds for a game between the New York Yankees and the Boston Red Sox might look like this:

New York Yankees: -120

-120 Boston Red Sox: +100

The Yankees are slight favorites. If you bet $120 on the Yankees and they win, you'd earn a profit of $100. The Red Sox have even odds, shown by the +100. This
means if you bet $100 on the Red Sox and they win, you'd also earn a profit of $100.

Moneyline odds in hockey

NHL moneyline odds for a game between the Toronto Maple Leafs and the Chicago Blackhawks might be displayed as:

Toronto Maple Leafs: -140

-140 Chicago Blackhawks: +120

If you put down $140 on the Maple Leafs and they win, you would earn a profit of $100.
</item 106>

<item 107>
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
</item 107>

<item 108>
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
</item 108>

<item 109>
MLB Winter Meetings tracker: Live updates on news, rumors, signings and trades for 2023 free agency (Sporting News, 2023-12-03T23:24:00+00:00)
He has been linked to Toronto and Los Angeles throughout the process.

Mariners considering Cody Bellinger

Date: Tuesday, Dec. 5

Source: Jon Morosi, MLB Network

Following the trade the Mariners made with the Braves, MLB Network's Jon Morosi believes Seattle has cleared payroll space and now has room to make a splash for
top free agent slugger Cody Bellinger. Seattle has Julio Rodriguez in center, but with Teoscar Hernandez still on the market and Jarred Kelenic now dealt, there
is room for him in the outfield.

Blue Jays 'believed' to have met with Shohei Ohtani

Date: Monday, Dec. 4

Source: Ken Rosenthal, The Athletic

While one report earlier Monday indicated Ohtani isn't expected to sign before the end of the Winter Meetings, the process seems to be moving along.
</item 109>

<item 110>
Top 25 MLB offseason trade candidates (Yardbarker, 2023-11-13T23:16:32+00:00)
It’d be tough to replace Kim’s overall production, though. He’s a plus defender at multiple infield spots.

He hit .260/.351/.398 with 17 home runs and stole 38 bases in 152 games. Trading Kim isn’t as damaging to the lineup as a Soto deal would be, but it’d be
tougher than parting with Grisham.

10. Gleyber Torres, 2B, Yankees

Another player one year from free agency, Torres is projected for a $15.3M salary in his last arbitration season. That’s below his market value but a notable
figure for a bat-first second baseman — a general profile that the league has devalued in recent years.

Torres was New York’s second-best offensive player in 2023, hitting .273/.347/.453 with 25 homers through 672 trips to the plate.

Even if they’re not interested in an extension, New York could hold Torres for his final season of club control. They’re already light on consistent hitting
beyond Aaron Judge.
</item 110>

<item 111>
MLB Betting Sites & Apps - The Best Baseball Sportsbooks 2023 (Sporting News, 2023-10-24T22:32:27+00:00)
Traditional bet types, such as moneylines, where one bets on the outright winner; run lines, which focus on the margin of victory; and totals that predict
combined team scores, are all readily available.

For those who relish a deeper drop into the game, BetMGM has a deep lineup of player and team prop bets. Whether it's forecasting a player's strikeouts in a
game or predicting the cumulative runs scored by a team, there's something for every strategy.

For the long-term visionaries, BetMGM rolls out an impressive array of futures bets. Fans can place wagers on outcomes such as which team will clinch its
division or which player will be honored as the league's Most Valuable Player.

See more:

Caesars Sportsbook

Caesars has a comprehensive suite of MLB odds to elevate the game-watching experience. That includes run lines, predicting the margin of victory; totals, where
bettors forecast the combined scores; and player props, focusing on individual milestones such as hits, home runs, or RBIs.
</item 111>

<item 112>
Amidst Managerial Shake-Ups, These 5 MLB Teams Are Looking for a New Leader: Who Are the Top Candidates? (Essentially Sports, 2023-10-30T22:30:39+00:00)
With that, he earned him the 2022 NL Manager of the Year Award. However, despite having baseball’s largest budget, the Mets ended their 2023 with a disastrous
75-87. Under the new president of baseball operations David Stearns, the organization is taking a fresh approach. The man who described 2023 as “the roller
coaster of disappointment and hope” presiding over the Mets views his limited options.

Gabe Kapler made the exit three days before the San Francisco Giants season’s conclusion; he could post as a suited candidate. Another likely possibility would
be Craig Counsell, who is nearing the end of his contract with the Milwaukee Brewers. Counsell is the guy to watch out for this summer because of his excellent
relationship with David Stearns. This newest president of baseball operations for the Mets is a former Brewer himself.
</item 112>

<item 113>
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
</item 113>

<item 114>
Top 25 MLB offseason trade candidates (Yardbarker, 2023-11-13T23:16:32+00:00)
MLBTR projects Verdugo for a $9.2M salary in his final season of arbitration. He’s coming off another league-average offensive showing, when he hit
.264/.324/.421 with 13 home runs through 602 plate appearances.

Verdugo hasn’t become the All-Star player the Sox envisioned when building the Mookie Betts return around him. He’s a solid regular, a high-contact hitter who
rates as a decent defender in right field.

8. Trent Grisham, CF, Padres

9. Ha-Seong Kim, 2B, Padres

If the Padres hold Soto, dealing Grisham and/or Kim could be an alternative means of trimming payroll. While neither is going to make anywhere near Soto money
in 2024, they’re each on mid-level salaries of note.

Grisham is projected for a $4.9M salary in his second-to-last season of arbitration.
</item 114>

<item 115>
MLB free agency tracker: Live updates on news, rumors, signings and trades after 2023 Winter Meetings (Sporting News, 2023-12-23T23:54:00+00:00)
Royals sign pair of veterans

Date: Friday, Dec. 15

Source: MLB.com's Anne Rogers

The Royals continue to splurge in the offseason. Per MLB.com's Anne Rogers, Kansas City signed outfielder Hunter Renfroe to a one-year, $5.5 million deal with a
player option for 2025 worth $7.5 million, as well as right-hander Michael Wacha to a two-year, $32 million deal with an opt-out after 2024.

The moves are the latest for the Royals, who already signed Seth Lugo, Will Smith and Garrett Hampson this offseason. The total commitments are now up to $82
million.

Tyler Glansow inks extension with Dodgers

Date: Friday, Dec. 15

Source: ESPN's Jeff Passan

The only question mark left in the Glasnow trade was the figures on the extension he'd wind up signing with the Dodgers. Now, the numbers are in, and the deal
is set to be completed.
</item 115>

<item 116>
MLB Winter Meetings tracker: Live updates on news, rumors, signings and trades for 2023 free agency (Sporting News, 2023-12-03T23:24:00+00:00)
Wade Miley back with Brewers on 1-year deal

Date: Monday, Dec. 4

Source: Ken Rosenthal, The Athletic and Jesse Rogers, ESPN

Amid a turbulent offseason, the Brewers will keep one piece of their rotation intact as Wade Miley has agreed to return on a one-year deal for 2024 with a
mutual option for 2025, per Rosenthal. According to Rogers, Miley will make a base salary of $7 million next season and the option is for $12 million with a
$1.5 million buyout.

The 37-year-old lefty started 23 games for Milwaukee last year, gong 9-4 with a 3.14 ERA.

Braves are reportedly 'engaged' with Shohei Ohtani's camp

Date: Monday, Dec.
</item 116>

<item 117>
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
</item 117>

<item 118>
M.L.B. Superstar Shohei Ohtani to Sign $700 Million Deal With Dodgers (The New York Times, 2023-12-09T22:04:02+00:00)
Ohtani has never played a postseason game in his big-league career.

“My sense is that he wants to be the best ever,” said St. Louis Cardinals outfielder Lars Nootbaar, who played with Ohtani last spring in the World Baseball
Classic, “but I don’t think he would ever publicly say that.”

Advertisement

Deferrals effectively lower the average annual value of Ohtani’s contract, giving the Dodgers greater flexibility as they attempt to navigate Major League
Baseball’s luxury-tax system, which includes penalties for teams that exceed certain thresholds.

A team’s luxury tax-payroll is calculated according to players’ average annual values, and discounted by deferrals. Mookie Betts, for example, has $115 million
deferred in his 12-year, $365 million contract with the Dodgers. Under the league’s calculations, the deferrals lower his average annual value from $30.4
million to $25.5 million.
</item 118>

<item 119>
Top 25 MLB offseason trade candidates (Yardbarker, 2023-11-13T23:16:32+00:00)
He allowed a 4.58 ERA over 177 innings this past season. That’s nearly two and a half runs higher than his sparkling 2.20 mark of the prior year. As is often
the case, his true talent probably lies somewhere in the middle.

Cease still missed plenty of bats — 27.3% strikeout rate, 13.6% swinging strike percentage — while issuing a few more walks than ideal. His fastball averaged
95.6 mph, down a tick from the preceding season.

The right-hander has shown the ability to pitch at an ace-caliber level. He is two seasons from free agency and projected for an $8.8M arbitration salary,
making him more affordable than the other high-end starting pitchers near the top of this list.

The extra year of control probably gives him more trade value than any of Burnes, Bieber or Glasnow. It also makes him less likely to be traded this offseason.
</item 119>

<item 120>
Top 25 MLB offseason trade candidates (Yardbarker, 2023-11-13T23:16:32+00:00)
18. Paul Blackburn, SP, A’s

Blackburn is arguably the most desirable realistic trade candidate on the Oakland roster. The A’s have torn things to the studs. They’re unlikely to compete
within the two remaining years of Blackburn’s arbitration window. The right-hander (30 next month) worked to a 4.43 ERA with a decent 22.4% strikeout rate over
103 2/3 innings this past season.

He’s projected for a $3.2M salary. A Blackburn trade isn’t going to be an offseason defining move, but he has a good chance to be flipped to a contender seeking
affordable back-end starting pitching.

19. Alek Manoah, SP, Blue Jays

Perhaps no player had a more disappointing 2023 performance than Manoah. Within one season, he went from Cy Young finalist to essentially unplayable. The
right-hander pitched to a 5.87 ERA over 19 big league outings.
</item 120>

<item 121>
Which M.L.B. Playoff Team Has the Most Daunting Home Field? We Ranked Them. (The New York Times, 2023-10-08T21:56:00+00:00)
The “intensity” of baseball in L.A. isn’t the same as it is in, say, St. Louis or Boston or any other city where athletes are the biggest celebrities in town.

Advertisement

But by the middle innings, Dodger Stadium is packed, and by the late innings of playoff games, the place has the over-the-top intensity of a Michael Bay car
chase (Mookie Betts as Bumblebee). More than one opposing pitcher this season had to tweak his PitchCom device to deal with the late-inning noise that came from
such a massive ballpark, one that once again held the largest total attendance in baseball this year.

“You’ve got a four-deck stadium,” Freddie Freeman said this summer. “It’s the only one in baseball. You’ve got 50,000 people, every single night here. For them
to go out of their way to make you feel good when you’re doing your job, it means a lot. I do appreciate it.
</item 121>

<item 122>
Amidst Managerial Shake-Ups, These 5 MLB Teams Are Looking for a New Leader: Who Are the Top Candidates? (Essentially Sports, 2023-10-30T22:30:39+00:00)
Houston won the 2022 World Series and two pennants while the 74-year-old was in charge. Despite the starry possibilities of winning, the Texas Rangers defeated
the Astros in the ALCS 2023.

With that seat now waiting to be warmed up, the future manager would manage a seasoned roster that appears ready to make another push at winning a World Series
after winning six of the previous seven AL West championships. However, given Luis Garcia’s Tommy John surgery and Lance McCullers Jr.’s forearm surgery, the
starting pitchers are expected to be shaky.

That said, there are some obvious options available to replace Dusty. One of the most sensible picks for a smooth transition would be Joe Espada, age 48. Since
2018, he has been the bench coach for the Astros. Baker relied on him in the dugout throughout his productive tenure as manager of Houston.
</item 122>

<item 123>
Which M.L.B. Playoff Team Has the Most Daunting Home Field? We Ranked Them. (The New York Times, 2023-10-08T21:56:00+00:00)
A young Orioles roster might be at risk of being shell-shocked on the road, but at home, this team is going to be treated as heroes from the start.

"Go crazy, Baltimore. You are the champions of the American League East." Kevin Brown on the call as the Orioles clinch the American League East and the No. 1
seed in the American League. pic.twitter.com/Q2eXPe4uYL — Awful Announcing (@awfulannouncing) September 29, 2023

Let’s just hope, when they go on the road, manager Brandon Hyde doesn’t forget to use his best reliever in a must-win game. That could be pretty bad.

No. 2: Los Angeles Dodgers Team Venue Opened Capacity Att.
</item 123>

<item 124>
How Did the Houston Astros Cheat in 2017? Everything to Know About a Dark Moment in MLB History (Essentially Sports, 2023-10-22T21:30:14+00:00)
And there began the story of the rise and decline of one of baseball’s biggest controversies.

The Story Behind the Cheating Scandal That Rocked the 2017 MLB Season

ADVERTISEMENT Article continues below this ad

Jeff Luhnow had always been more about the numbers than people. Wanting to take out the humanity factor from baseball, he was almost an outcast in the sport
when Jim Crane hired him. But his radical approach had worked in St. Louis, giving them two championships in six years. Why not the Bayou City next?

The Houston Astros had not seen a World Series title yet and hadn’t even made the playoffs since 2005. Apparently desperate for any measures, they resorted to
cheating. Perhaps the biggest surprise was that Luhnow didn’t consider his methods to be dishonest.

As it turned out, the Astros had stolen signs throughout the 2017 season and the beginning of 2018.
</item 124>

<item 125>
MLB free agency tracker: Live updates on news, rumors, signings and trades after 2023 Winter Meetings (Sporting News, 2023-12-23T23:54:00+00:00)
Rays-Dodgers working on a Tyler Glasnow trade

Date: Wednesday, Dec. 13

Source: Ken Rosenthal, The Athletic

The Rays and Dodgers are reportedly working on a trade that would send starting pitcher Tyler Glasnow to L.A. Rosenthal reports that the proposed deal would
also include OF Manny Margot going to the Dodgers, while the Rays would receive RHP Ryan Pepiot and OF Jonny Deluca.

Rosenthal clarified that the deal is not complete and changes are possible, but the base of the deal is Glasnow to the Dodgers.

Rowdy Tellez inks one-year deal with Pirates

Date: Tuesday, Dec. 12

Source: Robert Murray, FanSided

The Pirates have agreed to a one-year, $3.2 million contract with Rowdy Tellez. The deal includes an additional $800,000 in incentives.
</item 125>

<item 126>
MLB free agency tracker: Live updates on news, rumors, signings and trades after 2023 Winter Meetings (Sporting News, 2023-12-23T23:54:00+00:00)
Angels discussing Blake Snell

Date: Tuesday, Dec. 19

Source: Jon Morosi, MLB Network

The Angels came up empty on bringing back Ohtani. Now, they're looking to land another splashy name on the free-agent market. MLB Network's Jon Morosi reported
Los Angeles has had discussions with two-time Cy Young winner Blake Snell.

Per Morosi, the Angels are not believed to be a strong contender for Yamamoto, thus allowing them to put more of an effort on landing Snell rather than waiting
for Yamamoto to make a decision.

Cody Bellinger looking for package starting at $200 million

Date: Tuesday, Dec. 18

Source: Jesse Rogers, ESPN

With Ohtani signed to Los Angeles, Bellinger remains the top free-agent bat on the market. And he is clearly looking for a top-of-the-market contract.
</item 126>

<item 127>
MLB free agency tracker: Live updates on news, rumors, signings and trades after 2023 Winter Meetings (Sporting News, 2023-12-23T23:54:00+00:00)
Yoshinobu Yamamoto meets with Phillies

Date: Thursday, Dec. 14

Source: Jon Heyman, New York Post

The Phillies have not been one of the more frequent names connected to Yamamoto, however the Japanese free agent reportedly met with the team. The starting
pitcher has met with a number of teams, including the Dodgers, Mets, Yankees and Red Sox.

Philadelphia re-signed ace Aaron Nola this offseason, bringing back the powerful duo of Nola and Zack Wheeler. Adding Yamamoto would immediately give the
Phillies' one of the best rotations in baseball.

Cubs, Blue Jays the favorites for Cody Bellinger

Date: Wednesday, Dec. 13

Source: Jon Heyman, New York Post

The Blue Jays and Cubs were believed to be among the favorites to land Ohtani. But with the star two-way talent off to Los Angeles, the two are now believed to
be the favorites to land Cody Bellinger, according to Heyman.
</item 127>

<item 128>
MLB free agency tracker: Live updates on news, rumors, signings and trades after 2023 Winter Meetings (Sporting News, 2023-12-23T23:54:00+00:00)
While his power was inconsistent between seasons, Lee was a sought-after bat in free agency and drew heavy interest from the Padres as well.

Dodgers meeting with Yamamoto on Tuesday

Date: Tuesday, Dec. 12

Source: Russell Dorsey, Bally Sports

Bally Sports' Russell Dorsey reports the Dodgers met with Yoshinobu Yamamoto on Tuesday, extending Yamamoto's free agent four.

Yamamoto has already met with four teams and still plans to meet with the Red Sox and Blue Jays in the coming days.

Royals finalizing deal with SP Seth Lugo

Date: Tuesday, Dec. 12

Source: Anne Rogers, MLB.com

The Royals and starter Seth Lugo are finalizing a 3-year, $45 million contract, according to MLB.com's Anne Rogers.

The Padres stretched Lugo back into a full-time starter in 2023, and the 34-year-old posted a 3.57 ERA across 146.1 innings.
</item 128>

<item 129>
MLB Winter Meetings tracker: Live updates on news, rumors, signings and trades for 2023 free agency (Sporting News, 2023-12-03T23:24:00+00:00)
The Padres have reportedly sent Juan Soto to the Yankees in exchange for four pitchers and catcher Kyle Higashioka, according to the New York Post's Joel
Sherman. Soto immediately adds to a potent left-handed bat to a lineup sorely in need of some thump from the left side, and provides some much-needed support to
2022 AL MVP Aaron Judge.

MORE: Full Juan Soto trade details

Craig Kimbrel signs with Orioles

Date: Wednesday, Dec. 6

Source: Ken Rosenthal, The Athletic and Joel Sherman, New York Post

The Orioles are bolstering their bullpen, signing Craig Kimbrel to a one-year, $13 million deal, according to The Athletic's Ken Rosenthal. The NY Post's Joel
Sherman reported he has a $1 million buyout for 2025 and a $13 million club option. The 35-year-old right-hander amassed 23 saves in 69 innings in 2023 with a
3.26 ERA.
</item 129>

<item 130>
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
</item 130>

<item 131>
Point Spread Betting - What is a Point Spread Bet? (Sporting News, 2023-11-01T22:50:52+00:00)
A 115-104 Warriors win would mean they covered the spread by 11 points.

Point spread odds in baseball

In a hypothetical MLB matchup between the Yankees and the Red Sox, the Yankees are set as -1.5 favorites on the "run line" (baseball’s point spread). Betting on
the Yankees requires them to win by 2 or more runs.

For Red Sox bets to win, they must either secure a victory or lose by just 1 run. If the score ends Yankees 5, Red Sox 4, Red Sox bets win. Conversely, a 6-3
win for the Yankees covers the run line with a 3-run margin.

Point spread odds in hockey

At NHL betting sites, the "puck line" is akin to the point spread. In a game between the Canadiens and the Blackhawks, with the Canadiens as -1.5 favorites,
they'd need to win by 2+ goals for their bettors to win.
</item 131>

<item 132>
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
</item 132>

<item 133>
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
</item 133>

<item 134>
Top 25 MLB offseason trade candidates (Yardbarker, 2023-11-13T23:16:32+00:00)
The right-handed hitter owns a .241/.311/.471 line in just over 850 MLB plate appearances over the past two seasons. When he’s hot, he can carry a lineup.

He also strikes out more than 30% of the time and doesn’t have a defensive fit. Morel has played all three outfield spots and each of second base, third base
and shortstop in the majors. He hasn’t rated well anywhere.

The Cubs used him mostly at designated hitter this year and have suggested they’ll get him first base run in 2024. That’s not a great fit for a plus runner with
top-of-the-scale arm strength, yet Morel hasn’t shown himself capable of handling more important positions on a regular basis.

How teams project Morel defensively could impact both whether he’s traded and what kind of return the Cubs could receive. As a first baseman or DH, he’s a
fringe regular with a statistical profile that’d paint him as a lumbering slugger as opposed to a dynamic athlete.
</item 134>

<item 135>
MLB free agency tracker: Live updates on news, rumors, signings and trades after 2023 Winter Meetings (Sporting News, 2023-12-23T23:54:00+00:00)
Pavlovic added that it is very likely that Yamamoto ends up either in Los Angeles with the Dodgers, or New York with the Mets or Yankees.

Yamamoto met with Giants, won't decide on team until after Christmas

Date: Tuesday, Dec. 19

Source: Andrew Baggarly, The Athletic and Bob Klapisch, Newark Star-Ledger

San Francisco has been among the teams most heavily believed to be in on Yamamoto, and according to The Athletic's Andrew Baggarly, the team met with him in San
Francisco last week. Baggarly reported the Giants have been willing to "blow teams out of the water" to land Yamamoto, but noted he believes the crowded picture
for the Japanese ace could make it more challenging for the Giants to be the winner of the Yamamoto sweepstakes.

And fans will have to wait a bit longer before hearing a final resolution on his decision.
</item 135>

<item 136>
Yankees Gear Up for 2024 Season After Horrendous Year, But Could Letting This Star Go Spell Another Big Mistake? (Essentially Sports, 2023-10-10T22:30:19+00:00)
One name that is making the rounds for an exit is Gleyber Torres. Notably, the 26-year-old avoided arbitration ahead of the 2023 season and signed a $9.95
million contract. It was a brilliant move, given the requirements of the Bronx Bombers. Torres fulfilled it for most of the season to finish it on a high,
scoring 90 runs, 25 home runs, and 68 RBIs at an average of 0.273 and an OPS of 0.800. Torres also finished at the top of the batting charts for the team,
alongside captain Aaron Judge, clinching the most hits and recording an OBP of 0.347. The infielder also finished second in the fielding department behind the
team’s Gold Glove prospect, Anthony Volpe. The seasoned player made 80 double plays, with 563 chances created at a fielding percentage of 0.975.
</item 136>

<item 137>
Top 25 MLB offseason trade candidates (Yardbarker, 2023-11-13T23:16:32+00:00)
17. Dylan Carlson, CF, Cardinals

It was a bit of a surprise that Carlson didn’t change hands over the summer. Various reports suggested the Cards were making him available as they looked for
ways to add a controllable starter. It didn’t happen, but the same logic applies this winter.

Carlson has been surpassed by Lars Nootbaar as the starting center fielder. St. Louis needs multiple starting pitchers and will likely bring in at least one via
trade. Carlson probably has less value than he did before the deadline. Not only did he finish with a mediocre .219/.318/.333 batting line, he underwent
season-ending surgery on his left ankle in September.

There’d nevertheless be teams willing to take a shot on a former top prospect who looked like an average or better center fielder 12 months ago. Carlson is
projected for a modest $1.8M salary and has three years of arbitration control.

18.
</item 137>

<item 138>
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
</item 138>

<item 139>
M.L.B. Superstar Shohei Ohtani to Sign $700 Million Deal With Dodgers (The New York Times, 2023-12-09T22:04:02+00:00)
Shohei Ohtani’s singular pursuit of history, one man’s quest to rewrite the baseball world’s understanding of what is possible, reached another summit on
Saturday when he agreed to the largest contract in the annals of major North American team sports, a 10-year, $700 million contract with the Los Angeles
Dodgers, his agency CAA announced.

Advertisement

Ohtani announced his decision on Instagram. The deal ends years of feverish speculation about Ohtani’s future. Ohtani, a 29-year-old two-way sensation, has
captivated the industry since he left Japan for Major League Baseball heading into the 2018 season. He has done things that appeared impossible in the modern
era, feats that harkened back to Babe Ruth. As he traveled the country with the Los Angeles Angels this past summer, fans serenaded him with recruiting pitches.
When he entered free agency, a dozen teams lined up, curious to see if they could meet his eye.
</item 139>

<item 140>
MLB free agency tracker: Live updates on news, rumors, signings and trades after 2023 Winter Meetings (Sporting News, 2023-12-23T23:54:00+00:00)
Shohei Ohtani and Juan Soto have already found new homes, but much of the MLB offseason has yet to play out.

Japanese pitcher Yoshinobu Yamamoto is the focus of many teams as he prepares to sign a massive deal, while Blake Snell, Cody Bellinger and Jordan Montgomery
remain on the market. The trade market is also expected to be active once more dominoes fall, with Dylan Cease, Corbin Burnes and Tyler Glasnow among starters
who could be moved this winter.

The Winter Meetings are over, but because of the timeline of major decisions by Ohtani and Yamamoto, there could be a flurry of activity leading up to the end
of the year.

MORE: Why Shohei Ohtani signed with Dodgers over Blue Jays, other suitors

Sporting News is tracking the rumors, signings and trades as MLB free agency continues. Follow along below for the latest news.
</item 140>

<item 141>
MLB Winter Meetings tracker: Live updates on news, rumors, signings and trades for 2023 free agency (Sporting News, 2023-12-03T23:24:00+00:00)
Who will hand him that contract has been much more of a mystery. Little has been leaked about the top suitors for Ohtani beyond the usual suspects. Passan
reported that at least three teams initially believed to be in the running — the Mets, Rangers and Red Sox — are believed to be out now. The teams most likely
to still be in the mix are the Dodgers, Cubs, Blue Jays and Angels, with the Giants' status in the race for Ohtani unknown.

Star players could be traded

Date: Friday, Dec. 1

Source: Jeff Passan, ESPN

The free agency pool outside of Ohtani, Cody Bellinger, Blake Snell and Yoshinobu Yamamoto is a bit lacking in star power, but the trade market could ensure
several big-name players are on the move this offseason.
</item 141>

<item 142>
49ers cap space 2024: Why Chase Young trade may not be a pure rental for San Francisco (Sporting News, 2023-10-31T22:22:43+00:00)
Rashan Gary contract value

Length 4 years Total value $96 million AAV $24 million Guarantees $34.6 million

Young could hypothetically crack $100 million if he's allowed to hit the open market, but the Gary deal projection seems like a sensible ballpark for now.

Of course, the 49ers could also try to slap him with the franchise tag if they're worried about paying him and Bosa big bucks long-term. That was worth just
under $20 million last season, so that may look like San Francisco's best avenue toward keeping its Super Bowl window ajar.

However, one-year deals are often complicated to fit into smaller amounts of salary cap space, so the 49ers would likely prefer to get a long-term agreement in
place with Young to keep him. At the end of the day, franchising him may not be worth the hassle — even if he is easily the team's best free agent in 2024.
</item 142>

<item 143>
Is the Coverage on Taylor Swift and Travis Kelce’s Romance Nothing but Hype or a Pivotal Shift in NFL’s Century-Old Game Plan Towards Global Recognition?
(Essentially Sports, 2023-10-25T21:30:41+00:00)
Revisiting the NBA caricature back in time, the New York Knicks became the first all-Black team in 1979. But their fans made their disapproval very apparent.
“It wasn’t so much New York attitudes, but fans around the league let you know how they felt about you as an opponent and as a Black man as well,” Knicks star
Earl Monroe told Newsday.

USA Today via Reuters May 15, 2021; San Antonio, Texas, USA; Phoenix Suns forward Torrey Craig (12) and San Antonio Spurs forward Keldon Johnson (3) fight for
loose ball as Suns guards Devin Booker (1) and Chris Paul (3) look on in the third quarterat AT&T Center. Mandatory Credit: Scott Wachter-USA TODAY Sports

We could list out all the scandals, fights, and controversies here, but you get the idea.
</item 143>

<item 144>
Is the Coverage on Taylor Swift and Travis Kelce’s Romance Nothing but Hype or a Pivotal Shift in NFL’s Century-Old Game Plan Towards Global Recognition?
(Essentially Sports, 2023-10-25T21:30:41+00:00)
Billionaire entrepreneur Mark Cuban, who paid $1.8 million (approx.) in penalties on behalf of his team, the Dallas Mavericks, fondly remembered the former NBA
commissioner David Stern, on his death in January 2020. Stern came and instituted an anti-drug agreement and even banned All-Star player Michal Richardson for
life for drug abuse. The revitalized image of the NBA helped rake in the moolah from sponsors and made it more appealing to fans. He even went against the tide
to open up the Olympic basketball competition to NBA players resulting in the famous “Dream Team” of 1992. America has never failed to win a medal in the 19
Olympic basketball games that it has played since then.

ADVERTISEMENT Article continues below this ad

The NFL has had its fair share of, um, let’s say, “bumps” down the road as well.
</item 144>

<item 145>
Moneyline Betting - What is the Moneyline and How Does it Work? (Sporting News, 2023-11-01T21:25:48+00:00)
New Information: Changes in factors like player injuries, player substitutions, or even changes in weather conditions can affect the perceived outcome of an
event. When such information becomes public, sportsbooks may adjust the odds accordingly.

Changes in factors like player injuries, player substitutions, or even changes in weather conditions can affect the perceived outcome of an event. When such
information becomes public, sportsbooks may adjust the odds accordingly. Professional Bettors: Large wagers from sharp bettors or professional gamblers can
cause the lines to shift. These individuals often have insights or information that can influence the odds.

Large wagers from sharp bettors or professional gamblers can cause the lines to shift. These individuals often have insights or information that can influence
the odds. Initial Miscalculation: Sometimes, the initial odds set by oddsmakers may be perceived as offering value to bettors. In such cases, heavy betting on
one side might indicate that the initial odds were potentially "off," prompting an adjustment.
</item 145>

<item 146>
Yankees Gear Up for 2024 Season After Horrendous Year, But Could Letting This Star Go Spell Another Big Mistake? (Essentially Sports, 2023-10-10T22:30:19+00:00)
The Yankees are seeking a shift in their strategy, which has exceeded their initial expectations. This shift encompasses alterations in both offensive and
defensive personnel, and surprisingly, it involves Gleyber Torres. Although it is a reboot button from Brian Cashman for a better 2024, should the Yankees
refraining from including Torres? The answer is simple: they should indeed because of his worth as a player. It may sound huge as they expect Torres to earn $15
million, but it is not a big ask for the multibillion-dollar Yankees. The 2009 champions can easily fulfill this request without constraining their spending.

ADVERTISEMENT Article continues below this ad

Plus, Torres is the sole option for the Yankees at second base. With limited options available in the market, the team is in the circumstances to spend more.
And if the Yankees are for other infielders, they may have to reshuffle to make their place in the squad.
</item 146>

<item 147>
MLB free agency tracker: Live updates on news, rumors, signings and trades after 2023 Winter Meetings (Sporting News, 2023-12-23T23:54:00+00:00)
The Athletic's Ken Rosenthal reported Gurriel has re-signed a contract with the Diamondbacks.

According to ESPN's Jeff Passan, the deal is for $42 million over three years with a club option for a fourth year and an opt out after his second season with
the club.

Yamamoto dines with Mets owner

Date: Sunday, Dec. 17

Source: Joel Sherman, New York Post

The Mets continued their strong push for the top free agent available, Yoshinobu Yamamoto, by hosting the Japanese pitcher for dinner Saturday night at team
owner Steve Cohen's Connecticut home. Cohen and other top Mets officials previously flew to Japan to meet with Yamamoto on his home turf, so this is at least
the second time the key players have met face-to-face.

Sherman reports the bidding process for the 25-year-old "is supposed to intensify this week," with the Yankees, Dodgers, Giants, Red Sox, Phillies and Blue Jays
also in the mix.
</item 147>

<item 148>
Top 25 MLB offseason trade candidates (Yardbarker, 2023-11-13T23:16:32+00:00)
New York has subsequently walked back some of their statements about a possible retool. They’re still aiming to compete in ’24 even if they’re signaling they
won’t blow away the top of the free agent market.

First-year president of baseball operations David Stearns has twice publicly said he anticipates Alonso being the Opening Day first baseman in Queens. That
won’t stop teams from trying, but an offseason deal looks decidedly unlikely.

Others of note

A’s: Seth Brown

Braves: Vaughn Grissom

Brewers: Adrian Houser, Devin Williams, Brandon Woodruff

Cardinals: Alec Burleson, Tommy Edman, Nolan Gorman, Tyler O’Neill

Giants: J.D.
</item 148>

<item 149>
Which M.L.B. Playoff Team Has the Most Daunting Home Field? We Ranked Them. (The New York Times, 2023-10-08T21:56:00+00:00)
By Chad Jennings, C. Trent Rosecrans and Stephen J. Nesbitt

In one American League Wild Card Series, the whole thing turned on a play designed around crowd noise. It was too loud at Target Field, Twins shortstop Carlos
Correa realized, for the third-base coach to warn Blue Jays baserunners about a developing pickoff play. The Twins used the noise to their advantage, picked off
Vladimir Guerrero Jr. and secured a two-game sweep.

Advertisement

In the other AL Wild Card Series, empty seats were everywhere. The Rays are an excellent team that thrives on their underdog status — low payroll, injured
players, they always find a way — but playing in front of two of the smallest postseason crowds in the past 100 years, the Rays were swept by a Rangers team
that had nine fewer wins in the regular season. The indifference was deafening.

Home-field advantage, it turns out, just isn’t the same from one ballpark to the next.
</item 149>

<item 150>
MLB Betting Sites & Apps - The Best Baseball Sportsbooks 2023 (Sporting News, 2023-10-24T22:32:27+00:00)
You’re betting on which team you believe is going to win the game. Each team is given odds by the sportsbook to indicate their perceived chances of winning. The
underdog is represented by a positive (+) number, and the favorite is represented by a negative number (-).

Similar to a point spread in other sports, the run line bet gives the underdog a handicap of 1.5 runs in the game. The underdog needs to lose by one run or win
outright for bets on them to be successful, while the favorite in the game needs to win by two runs or more to cover the spread.

Totals bets, also known as over/unders, focus on the combined number of runs both teams score. Oddsmakers assign a total number of runs, and bettors must decide
if the two teams will score over or under that predicted total. The actual winner of the game doesn’t matter.

You’ll find these staple bet types at every online sportsbook that supports MLB betting.
</item 150>

<item 151>
MLB Winter Meetings tracker: Live updates on news, rumors, signings and trades for 2023 free agency (Sporting News, 2023-12-03T23:24:00+00:00)
The winter meetings end on Thursday.

Yoshinobu Yamamoto meeting with Yankees, already met with Mets

Date: Wednesday, Dec. 6

Source: Jon Morosi, MLB Network and Will Sammon, The Athletic

The Yankees could be on the verge of adding Soto, but they might not be done. The Yankees are reportedly going to meet with Yoshinobu Yamamoto in New York, the
top pitcher on the market, on Monday. MLB Network's Jon Morosi reported New York is considered to be one of the top teams to sign him, along with the Red Sox,
Giants, Dodgers and Cubs.

That will be the second time Yamamoto has met with a New York team. He reportedly already met with Mets owner Steve Cohen in Japan last week.

'Decent chance' Corbin Burnes is traded this winter

Date: Wednesday, Dec.
</item 151>

<item 152>
Unraveling Potential Reasons Why the Dodgers May Not Pursue Shohei Ohtani and Mike Trout in Free Agency Despite Their Availability (Essentially Sports,
2023-11-18T21:21:03+00:00)
Do the Dodgers have the budget to afford Ohtani and Trout on the same roster?

ADVERTISEMENT Article continues below this ad

Shohei Ohtani’s next projected contract value is predicted to be around $500–$600 million. If it goes through, he will break Trout’s biggest MLB deal record of
12 years, $426.5 million. Now, we all know that the Dodgers have deep pockets; they have managed to maintain quite a costly lineup this season valued at $283
million. But can they afford two of baseball’s biggest superstars at full value?

Now, with Trout’s $426.5 million tagline, the slugger has an annual salary of about $35.45 million. He still has seven years left on his Angels contract, so get
him in blue, the Dodgers will have to pay $248.15 million plus any extension value.
</item 152>

<item 153>
M.L.B. Superstar Shohei Ohtani to Sign $700 Million Deal With Dodgers (The New York Times, 2023-12-09T22:04:02+00:00)
He did this while making starts and dealing with a torn ligament in his elbow.

Only one stage remains for Ohtani. He has never played a postseason game in the majors. As the Angels foundered in recent years, Ohtani became more vocal about
his desire to play for a winner. Now he has the chance to make a different kind of history.

Required reading

(Photo: Stacy Revere / Getty Images)
</item 153>

<item 154>
Unraveling Potential Reasons Why the Dodgers May Not Pursue Shohei Ohtani and Mike Trout in Free Agency Despite Their Availability (Essentially Sports,
2023-11-18T21:21:03+00:00)
The Los Angeles Angels have gone through a tough year. After a heartbreaking 2023 season, they now have to cope with the impending exit of their star two-way
star, Shohei Ohtani. The team is also open to trading their nine-time Silver Slugger hitter Mike Trout, should he request it. In a huge miss, a team that
couldn’t do well even with two of the league’s biggest talents on their roster may lose said stars at the same time. Will they choose to stay in LA?

America’s Favorite Video Today

The Halos’ cross-town rivals, the Los Angeles Dodgers, have been eyeing the dynamic Troutani duo for a long time. However, despite fans’ expectations, the
Dodgers’ Ohtani-Trout conquest might not take place—and for good reasons.

Do the Dodgers have the budget to afford Ohtani and Trout on the same roster?
</item 154>

<item 155>
Top 25 MLB offseason trade candidates (Yardbarker, 2023-11-13T23:16:32+00:00)
While the offseason has gotten rolling, trade season hasn’t quite arrived. The Tigers acquired Mark Canha from Milwaukee in the biggest swap of the first couple
weeks. Otherwise, the GM Meetings simply served to set the stage for future transactions.

That’ll surely involve some notable trades. Unlike the summer deadline, projecting which players will change hands is difficult at this stage of the offseason.

Aside from the A’s, there aren’t any teams clearly in rebuild mode. Clubs like the Rockies, Royals, White Sox, Nationals and Angels have uphill paths to
contention, yet none has indicated they’re prepared to punt on the 2024 season entirely.

The Padres, Twins, Rays, Brewers and Guardians are all aiming to contend but have questions about their payroll. That’s standard operating procedure for Tampa
Bay, Milwaukee and Cleveland. San Diego and, to a lesser extent, Minnesota have shown a willingness to spend in recent years but are scaling back — in both
cases, likely tied to their uncertain local television rights contracts.
</item 155>

<item 156>
MLB free agency tracker: Live updates on news, rumors, signings and trades after 2023 Winter Meetings (Sporting News, 2023-12-23T23:54:00+00:00)
And fans will have to wait a bit longer before hearing a final resolution on his decision. The Newark Star-Ledger's Bob Klapisch reported Yamamoto isn't
expected to make a decision until after Christmas, and that it could run until around Jan. 1-4.

Pirates re-sign franchise legend Andrew McCutchen

Date: Tuesday, Dec. 19

Source: Jason Mackey, Pittsburgh Post-Gazette

The Pirates have been making a few veteran free-agent signings to bolster the rotation. Now, they're bringing back a franchise icon. Pittsburgh has reportedly
inked Andrew McCutchen to a one-year, $5 million.

McCutchen enjoyed a solid return to Pittsburgh in 2023, slashing .256/.378/.397 with 12 home runs in 112 games. It was his first season in Pittsburgh since
2017.

Angels discussing Blake Snell

Date: Tuesday, Dec.
</item 156>

<item 157>
MLB free agency tracker: Live updates on news, rumors, signings and trades after 2023 Winter Meetings (Sporting News, 2023-12-23T23:54:00+00:00)
The Pirates also added another left-hander who pitched in 2023 for an AL West team in Marco Gonzales, though he had an offseason stop in Atlanta in the middle.

Bidding for Yamamoto begins Monday

Date: Monday, Dec. 18

Source: Jeff Passan, ESPN

There has been plenty of speculation about offers sent over to Yamamoto to this point, but Passan reports he has yet to receiver any formal offers. However,
that will start to change on Monday, with the bidding slated to begin.

Braves cut Matt Carpenter after trying to trade him

Date: Monday, Dec. 18

Source: Robert Murray, FanSided

Atlanta reportedly was hoping to trade Matt Carpenter after acquiring him in a deal earlier this offseason from the Padres. The team acquired him and took on $4
million along with trading for Ray Kerr, but was looking to deal away his contract to someone else, according to The Athletic's Ken Rosenthal.
</item 157>

<item 158>
NASCAR Might Have Just Saved Themselves With the $7.7 Billion Media Rights Deal (Essentially Sports, 2023-12-01T20:55:57+00:00)
Discovery, those races are going to be simulcast not just on MAX streaming but also on TNT and TNT is cable, not a free-to-air channel.”

Stern continued explaining how it can come back to haunt. He said, “You have that on the cable subscription. So, the number of races that are going down that
have been on the network, that’s what teams are concerned about because the ratings will probably be lower.”

ADVERTISEMENT Article continues below this ad

With not every fan having access to all platforms, it is a tricky situation both for the fans and NASCAR. However, the sanctioning body has gone ahead and made
its move with the new media rights deal. Now, it remains to be seen how the execution part works out. For now, it looks like NASCAR has secured itself well by
bringing more money to the table.

Kyle Larson Believes NASCAR’s Multi-Billion Dollar Media Rights Deal Is a Step in the Right Direction Despite Fans’ Backlash
</item 158>

<item 159>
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
</item 159>

<item 160>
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
</item 160>

<item 161>
49ers cap space 2024: Why Chase Young trade may not be a pure rental for San Francisco (Sporting News, 2023-10-31T22:22:43+00:00)
That is good for the seventh-least in the NFL.

That said, the 49ers are equipped to increase their cap space with relative ease. How? Well, they have at least one player on their roster, Randy Gregory, who
has an eight-digit salary but doesn't have any guaranteed money left on his deal. That means that the 49ers could release him without taking a dead-cap hit,
which is a financial term for when a player no longer on the roster is still owed guaranteed money; that would open up $14 million more in cap space.

Elsewhere, the team has 10 other players on the active roster set to have cap hits of at least $14.1 million who could restructure or extend their contracts.

When NFL teams restructure contracts, they typically take a player's base salary — which is accounted for in a one-year duration — and turn it into some sort of
signing bonus.
</item 161>

<item 162>
Unraveling Potential Reasons Why the Dodgers May Not Pursue Shohei Ohtani and Mike Trout in Free Agency Despite Their Availability (Essentially Sports,
2023-11-18T21:21:03+00:00)
Isn’t it better to have a consistently wounded soldier than risk losing an overperforming one in a game of chances?

ADVERTISEMENT Article continues below this ad

Why would Mike Trout switch to another Los Angeles team?

Trout has been pretty persistent about sticking with the Los Angeles Angels from the very start. The team has been transparent about not stopping him should he
choose to play for another team, but he does not want to do that. However, it seems that the Angels will have a hard time affording a player like Trout in the
foreseeable future, as they have to win a good number of games to stay in the playoffs and keep a steady income of revenue throughout the seasons. Considering
their 73-game win record this season, that seems like a pipe dream right now.

ADVERTISEMENT Article continues below this ad

Trout is 32 years old, which means that he has already hit the MLB average retirement age of 30.
</item 162>

<item 163>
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
</item 163>

<item 164>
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
</item 164>

<item 165>
How Did the Houston Astros Cheat in 2017? Everything to Know About a Dark Moment in MLB History (Essentially Sports, 2023-10-22T21:30:14+00:00)
The phrase “Take the trash out” took a life of its own.

Facing Cheating Allegations, Tom Brady’s Successor Mockingly Asserts that He’s not a Houston Astros Fan

ADVERTISEMENT Article continues below this ad

But it wasn’t just baseball fans who were furious, other sports also considered it a tragedy. Fair play is taken seriously; no one likes being cheated out of an
award. Even NBA star LeBron James spoke out in criticism against Houston.

Has MLB Taken Any Action to Stop It From Happening Again?

Before the details of the scandal came out, MLB had handed out warnings here and there against sign stealing. After this fiasco, new restrictions in 2020
prevented the video replay from including the catcher’s signs. In 2022, PitchCom devices also debuted. They allow a pitcher to communicate with the catcher
without signs and a few other players on the field can also wear it. But will these tactics help?
</item 165>

<item 166>
49ers cap space 2024: Why Chase Young trade may not be a pure rental for San Francisco (Sporting News, 2023-10-31T22:22:43+00:00)
However, that seems a bit light considering that it includes a couple of interior defensive linemen — Dre'Mont Jones and Zach Allen — among his closest
comparisons.

It seems more likely that Young will be paid to his potential as well, considering that he missed a lot of time in Years 2 and 3 with injuries. Thus, he may end
up being highly paid in terms of average annual value (AAV) but he may see lower-end guarantees.

At the end of the day, however, the deal that seems most likely to suit him is one similar to the extension that the Packers gave Rashan Gary.

Gary is set to have an AAV of $24 million over the duration of that contract while making $96 million over four years. However, only $34.6 million of that deal
is guaranteed, as Gary was inconsistent to start his career and dealt with a torn ACL in 2022.
</item 166>

<item 167>
NFL awards odds: Six longshots bettors should consider for MVP, OPOY, DPOY and more (Sporting News, 2023-12-05T20:45:25+00:00)
But there is a solid chance he does not hit that mark. Of Miami's five remaining opponents, four have pass defenses ranked in the league's top eight. If he
slows down, someone like CeeDee Lamb could catch up.

Based on his current season average, Lamb is on track for close to 1,600 yards, but based on his production over the last seven games, he could finish with
closer to 1,800 yards.

He will probably need Hill to fade down the stretch to have a shot. But if Hill does and he continues to produce, Lamb could steal OPOY from Hill.

Defensive Player of the Year

Current favorite(s): Micah Parsons , Myles Garrett , and T.J. Watt

, Myles Garrett , and T.J. Watt Longshot: Danielle Hunter

Hunter leads the league in tackles for a loss and is third in sacks with 13.5 (behind Khalil Mack and Watt).
</item 167>

<item 168>
Bryce Harper 'Atta Boy' controversy, explained: Why Orlando Arcia's comments led to backlash, Alanna Rizzo rant (Sporting News, 2023-10-13T21:58:11+00:00)
Win and it goes away. Period."

The incident elicited a response from the Baseball Writers Association of American (BBWAA), which defended Mintz, a BBWAA member.

"For the record, Jake is a BBWAA member in good standing and has earned the right to be credentialed through his hard work and quality baseball coverage," the
BBWAA wrote in the statement. "To assert otherwise, in vulgar terms, is both unprofessional and unacceptable. The BBWAA is deeply troubled that the league's own
network would permit the disparaging of one of our members in this fashion. Scrutinizing our work is part of the territory but comments such as these should
have no place on MLBN."

Following the backlash to her comments, Rizzo apologized on "High Heat" to Mintz and the BBWAA. She said her comments were "completely inappropriate, it was
inaccurate and it was beyond unprofessional.
</item 168>

<item 169>
Which M.L.B. Playoff Team Has the Most Daunting Home Field? We Ranked Them. (The New York Times, 2023-10-08T21:56:00+00:00)
Jorge Soler to the moon? Nah, we’ll go with Chris Burke ending what was then the longest game in MLB postseason history in both time (5 hours, 50 minutes) and
innings (18) with a walk-off home run with one out in the 18th inning in the 2005 NLDS. Burke didn’t start the game but pinch-ran for Lance Berkman in the 10th.
Roger Clemens came into the game for Houston in the 16th and pitched three scoreless to pick up the win. But it is Burke’s homer that will always be remembered.

Our take: We get it, Houston. We also think your ballpark should be in the top half of this list. One of our writers called it “the loudest stadium I’ve ever
attended, by at least one standard deviation.” The Astros sold out the building 23 times this year. They drew 3 million fans for the first time since 2007.
</item 169>

<item 170>
Bryce Harper 'Atta Boy' controversy, explained: Why Orlando Arcia's comments led to backlash, Alanna Rizzo rant (Sporting News, 2023-10-13T21:58:11+00:00)
The only difference was that Janes did not name the player.

The reporting of Arcia's comments proved to be divisive across the baseball community. Among the most prominent to call out Mintz was Rizzo. The "High Heat"
co-host said she was irritated by "bloggers or podcasters" going into the clubhouse and "ruining it for the rest of us" when "some jackoff comes in at the end
of the season that gets a credential, God only knows why." She called the clubhouse "a sacred place" and defended the players who were upset by the reporting of
Arcia's comments, before she called Mintz out by name.

MORE: Every time Nick Castellanos has interrupted a somber moment with a home run

"First of all, this guy, Jake Mintz, that's not even a reporter," Rizzo said. "That's taking away from true reporters and true journalists.
</item 170>

<item 171>
MLB Winter Meetings tracker: Live updates on news, rumors, signings and trades for 2023 free agency (Sporting News, 2023-12-03T23:24:00+00:00)
Even though stud reliever Yennier Cano emerged as the top candidate to take the job, Kimbrel could bolster the back end of the O's bullpen.

Victor Caratini lands with Astros

Date: Tuesday, Dec. 5

Source: Chandler Rome, The Athletic and Mark Feinsand, MLB.com

Veteran catcher Victor Caratini is headed to Houston on a two-year deal worth $12 million. The 30-year-old will serve as the backup to new starter Yainer Diaz
now that Martin Maldonado has moved on.

Caratini filled a similar role in Milwaukee the last two years, slashing .259/.327/.383 with seven home runs in 62 games in 2023.

Pirates acquire Marco Gonzales from Braves

Date: Tuesday, Dec.
</item 171>

<item 172>
Amidst Managerial Shake-Ups, These 5 MLB Teams Are Looking for a New Leader: Who Are the Top Candidates? (Essentially Sports, 2023-10-30T22:30:39+00:00)
Baker relied on him in the dugout throughout his productive tenure as manager of Houston.

Apart from him, Buck Showalter, former New York Mets manager, Don Mattingly, Toronto Blue Jays bench coach, and A. J. Hinch, Detroit Tigers manager could be
other possibilities.

Next Up Is Cleveland Guardians

Following an 11-year tenure with Cleveland that included leading the team to a 921-757 record (.549), six playoff trips, and the 2016 AL pennant, Terry Francona
announced his resignation. The record made him the winningest manager in franchise history. He had managed the Guardians till the conclusion of the 2023 season,
but now, owing to health concerns, he decides to put his wellbeing first.

Since Cleveland usually has one of the lowest payrolls in baseball, the team’s lineup won’t be receiving a lot of outside reinforcement.
</item 172>

<item 173>
Is the Coverage on Taylor Swift and Travis Kelce’s Romance Nothing but Hype or a Pivotal Shift in NFL’s Century-Old Game Plan Towards Global Recognition?
(Essentially Sports, 2023-10-25T21:30:41+00:00)
From Colin Kaepernick taking a knee during the national anthem to protest against racism, to domestic violence by players, to the Deflategate and Bountygate
scandals. But there have been bigger crises as well. The Union of Concerned Scientists accused the NFL of trying to intimidate scientists studying the link
between CTE and pro football. The NFL is already way past other leagues in terms of revenue, and now with the pivotal shift in its strategy, “America’s favorite
pastime” is on its way to world domination.

ADVERTISEMENT Article continues below this ad

Editorial Disclaimer: The views expressed are those of the author and do not necessarily reflect the views of EssentiallySports.

Watch This Story: Will Patrick Mahomes Eclipse Tom Brady as the NFL Goat? Travis Kelce Responds
</item 173>

<item 174>
NASCAR Might Have Just Saved Themselves With the $7.7 Billion Media Rights Deal (Essentially Sports, 2023-12-01T20:55:57+00:00)
He said, “NASCAR is in a tough situation because they had to deliver more money as well and clearly if they went this route, that’s a good indication that’s
because they had to go this route to deliver more money for the industry.”

While NASCAR secured an impressive deal, there could be downsides to it and Stern explained it beautifully.

Adam Stern points out a key potential drawback with NASCAR’s new media rights deal

Safe to say, NASCAR has been struggling to keep their teams happy in terms of profitability. Since the introduction of the Next Gen cars, it has only become
more difficult for the Cup Series teams and teams in other competitions. While they have taken a commercial hit, they have piled up pressure on NASCAR to help
out in this case.

ADVERTISEMENT Article continues below this ad

In addition to that, Sports Business Journalist Adam Stern detailed one important issue with the new media rights deal. Speaking on the same podcast, he said,
“When you look at the deal with Warner Bros.
</item 174>

<item 175>
MLB Winter Meetings tracker: Live updates on news, rumors, signings and trades for 2023 free agency (Sporting News, 2023-12-03T23:24:00+00:00)
Follow for any signings and trades from Nashville.

MLB Winter Meetings rumors, news, signings

Diamondbacks reportedly land Eduardo Rodriguez

Date: Wednesday, Dec. 6

Source: Jeff Passan, ESPN

The reigning NL champions have landed one of the free agent market's top pitchers. Left-hander Eduardo Rodriguez has reportedly agreed to a four-year contract
with Arizona worth around $20 million per year, according to ESPN's Jeff Passan. The deal is still pending a physical, per Passan's report.

A season ago, Rodriguez posted a career-low 3.30 ERA across 152.2 innings with the Tigers, and pitched to a 3.66 FIP. He decided to opt out of his deal with
Detroit to test the free-agent market.

Juan Soto reportedly traded to Yankees

Date: Wednesday, Dec. 6

Source: Joel Sherman, New York Post

The biggest star on the trade market has reportedly been traded.
</item 175>

<item 176>
MLB free agency tracker: Live updates on news, rumors, signings and trades after 2023 Winter Meetings (Sporting News, 2023-12-23T23:54:00+00:00)
In 10 years in Nippon Professional Baseball, Matsui has a 2.40 ERA across 659.2 innings of work. In 2023, he posted a 1.57 ERA in 57.1 innings and racked up 39
saves for the Golden Eagles.

Giants ink catcher Tom Murphy to two-year contract

Date: Monday, Dec. 18

Source: Ken Rosenthal, The Athletic

The Giants are adding some catching depth. The Athletic's Ken Rosenthal reported San Francisco has agreed to a two-year, $8 million contract with the Giants.
Murphy appeared in only 47 games for the Mariners in 2023, but had a standout year at the plate, slashing .290/.335/.538 with eight home runs. He joins a
catching room that also features breakout 2023 rookie Patrick Bailey and Joey Bart.
</item 176>

<item 177>
Shohei Ohtani rumors tracker: Latest news, updates on free agent's MLB future (Sporting News, 2023-11-27T21:20:11+00:00)
Well, another sport-shaking signing. They already poached Craig Counsell from the rival Brewers to be their new manager, and it would be shocking if they didn’t
make a corresponding player-acquisition move. Ohtani’s at the top of the list.

Ohtani could potentially sign before Winter Meetings

Date: Nov. 11

Source: Alden Gonzalez, ESPN

Pretty much everyone in baseball would LOVE for this to happen. The team that winds up signing him, of course, will kick the Ohtani hype machine into gear ASAP.
Not only is there merchandise to sell, but the front office will use that signing to help lure other potential free agents, maybe even for a “play with Ohtani”
discount. But even for the other teams, knowing that Ohtani is off the board relatively soon into the offseason would allow them to shift to other priorities,
like trading for Juan Soto or deciding which free-agent pitchers to pursue with the money that might have been earmarked for Ohtani.
</item 177>

<item 178>
Unraveling Potential Reasons Why the Dodgers May Not Pursue Shohei Ohtani and Mike Trout in Free Agency Despite Their Availability (Essentially Sports,
2023-11-18T21:21:03+00:00)
Pitchers or Hitters? Who Will the Dodgers Prioritize This Free Agency?

The Dodgers have been in dire need of pitchers for a few seasons. Their current highest strikeout rate by a pitcher in a single postseason is 137 SOs by Clayton
Kershaw, followed by 119 SOs by Bobby Miller and 117 SOs by Julio Urias. With Shohei Ohtani’s high strikeout rate of 167 this season, he’ll be an invaluable
addition to the team. However, there’s a little hiccup that could keep that from happening.

Ohtani will not be available to pitch throughout the 2024 season due to an elbow ligament injury he’s currently recovering from. Given the pitcher’s unavoidable
absence, it will not be advisable for the Dodgers to hire him until 2025. Yes, Ohtani does have magnificent hitting form as well.
</item 178>

<item 179>
Bryce Harper 'Atta Boy' controversy, explained: Why Orlando Arcia's comments led to backlash, Alanna Rizzo rant (Sporting News, 2023-10-13T21:58:11+00:00)
After the game, Mintz wrote a well-reported story on how the Braves pulled off the improbable comeback, coming back from down four runs at one point, to win the
game, and deep in the article, wrote the following:

Kevin Pillar's young son, sporting a custom "Money Mike" headband, waddled over to his favorite center fielder for a fist bump. Third-string catcher Chadwick
Tromp strutted by Harris' locker offering a congratulatory "Mike is him!" All while Braves shortstop Orlando Arcia cackled emphatically about Harper's
misfortune, bellowing "ha-ha, atta-boy, Harper!" repeatedly as reporters circled the room.

As Mintz pointed out, he was not the only one to allude to the celebration from Arcia. The Washington Post's Chelsea Janes also wrote about it, saying that one
of Harris' teammates was yelling, "Atta boy Harper."
</item 179>

<item 180>
N.F.L. Executives on the Biggest Questions Facing Super Bowl Contenders (The New York Times, 2023-10-16T23:58:53+00:00)
Randy Mueller raised the thought last week, recalling examples from his career as a GM when offering a pick one round higher than a prospect’s actual draft
round proved alluring. Detroit used a third-round choice for Hooker, who is recovering from ACL surgery. Hooker would have been valued higher if healthy. Could
that be true again at some point in the future?

• News that Indianapolis Colts rookie quarterback Anthony Richardson might undergo season-ending shoulder surgery could carry a silver lining. Richardson got to
play enough for the Colts to evaluate where he stands, but if he shuts it down for the season, neither he nor the team would have to suffer through a full
season of growing pains. Gardner Minshew’s three-pick game against Jacksonville on Sunday works against the idea Indy is better positioned to compete with the
journeyman in the lineup, but most coaches and execs I’ve spoken with believe that to be the case in the short term.
</item 180>

<item 181>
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
</item 181>

<item 182>
World Series 2023 live score: Rangers vs. Diamondbacks updates, highlights, results from Game 4 (Sporting News, 2023-10-31T22:00:04+00:00)
Rangers 5, Diamondbacks 0

8:43 p.m. 2-RUN HOME RUN — Corey Seager has broken this game open! The 2020 World Series MVP has three hits in this series, but they're all home runs. He takes
Kyle Nelson deep and gives the Rangers a commanding 5-0 lead.

COREY SEAGER STRIKES AGAIN 💥



📺: FOX pic.twitter.com/oKytcm45H6 — FOX Sports: MLB (@MLBONFOX) November 1, 2023

Rangers 3, Diamondbacks 0

8:39 p.m. 2-RUN TRIPLE — There goes Semien! He hits on just inside the foul line, and it takes an eternity for Lourdes Gurriel Jr. to get to it. Two runs score.
It's 3-0, Rangers.

2-run triple for Marcus Semien!



The @Rangers came out swinging!
</item 182>

<item 183>
MLB Betting Sites & Apps - The Best Baseball Sportsbooks 2023 (Sporting News, 2023-10-24T22:32:27+00:00)
Beyond these, game props allow bets on specific game events, while player futures bets provide the chance to predict longer-term outcomes like season MVPs or
rookie of the year honors.

Caesars also has a cash-out option that allows you to settle bets early to guarantee a payout (though at a reduced amount).

See more:

Bet365 Sportsbook

One of the world's premier sportsbooks, Bet365, has marked its presence in the US, notably emphasizing its Major League Baseball odds. Now accessible in many
states and expected to grow further, Bet365 posts daily MLB odds boosts. The Bet365 app is perfect for rookie bettors yet also offers customized displays for
seasoned MLB wagering veterans.

A significant highlight is the platform's live-betting feature, allowing real-time bets on MLB games.

See more:

BetRivers Sportsbook

BetRivers stands out for its comprehensive Major League Baseball betting offerings. Bettors are presented with a wealth of stats and insightful tips related to
upcoming games, enhancing the decision-making process.
</item 183>

<item 184>
Unraveling Potential Reasons Why the Dodgers May Not Pursue Shohei Ohtani and Mike Trout in Free Agency Despite Their Availability (Essentially Sports,
2023-11-18T21:21:03+00:00)
Unfortunately, Trout has become a victim of an injury streak, starting in 2022. He got his hands, left groin, back, and foot injured five times in the entire
season; in 2023, he faced two hand injuries in two consecutive months.

Despite his injury-prone history, the more logical option for the Dodgers would be to choose Trout over Ohtani; the team will not be able to afford them both at
the same time. Trout comes with a cheaper price tag of $35.45 million compared to Ohtani’s projected $48.63 million. The Dodgers could use his All-Star form in
between injuries if he still keeps getting them in 2024. With Shohei Ohtani, the Dodgers would be wasting a year letting him play at-bat, with a high chance of
getting him further injured and missing more pitching time.
</item 184>

<item 185>
49ers cap space 2024: Why Chase Young trade may not be a pure rental for San Francisco (Sporting News, 2023-10-31T22:22:43+00:00)
It doesn't seem likely that any of the players listed above would be cut or traded as all are owed hefty guarantees and come with big dead-cap hits; but the
49ers could trim from the margins of the roster if they need just a bit more cap space to keep Young around.

But a restructuring of contracts will almost certainly happen in San Francisco during the offseason; it's just a matter of which and how many players will get
that treatment and whether those funds will be allocated to Young or other portions of the roster.

IYER: Grading the Chase Young to the 49ers trade

Chase Young contract projection

Assessing how San Francisco can try to keep Young also includes looking at what Young's value might be on the open market. It's likely that the 24-year-old will
get a large payday as a free agent, but it's just a matter of how big it will be.

Spotrac.com projects that Young should make about $17.8 million annually on a four-year deal.
</item 185>

<item 186>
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
</item 186>

<item 187>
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
</item 187>

<item 188>
49ers cap space 2024: Why Chase Young trade may not be a pure rental for San Francisco (Sporting News, 2023-10-31T22:22:43+00:00)
That will make it easier for them to focus on keeping Young if they so desire.

As such, fans should view his acquisition as more of an audition to remain with the 49ers than a pure rental.
</item 188>

<item 189>
Amidst Managerial Shake-Ups, These 5 MLB Teams Are Looking for a New Leader: Who Are the Top Candidates? (Essentially Sports, 2023-10-30T22:30:39+00:00)
2023 has been a topsy-turvy year for many teams. While some have outshone others, these 5 teams are at a crossroads, with a common stifling problem. Amid the
heavy restructuring that many of the MLB teams have seen of late, there are pentagonal vacancies for managers. The New York Mets, the Los Angeles Angels, the
Houston Astros, the Cleveland Guardians, and the San Diego Padres are in dire need of filling up the managerial position as the year ends.

America’s Favorite Video Today

While some team representatives skim through names within the MLB world, some hope to look for an outside hire. It could be a risky state for all of them.
Nevertheless, there are many possibilities and roadblocks one might encounter. Be it budgetary issues, past performance, or availability of candidates, these
teams have not had success in putting a pin on one candidate. That said, the skipper market is abuzz!
</item 189>

<item 190>
MLB Winter Meetings tracker: Live updates on news, rumors, signings and trades for 2023 free agency (Sporting News, 2023-12-03T23:24:00+00:00)
Verdugo had been the Red Sox's starting outfielder for the last four seasons, coming over as the centerpiece in the trade that sent Mookie Betts to the Dodgers.
Verdugo hit .281 with 43 home runs, 206 RBI and 16 stolen bases over 2,071 plate appearances with Boston. He also led the American League in outfield assists in
2020 and 2023.

In return, Boston will get Weissert and two pitching prospects headlined by Fitts — the Yankees' No. 4-ranked pitching prospect and 12-ranked prospect overall.

Relievers Yates, Devenski get one-year deals for 2024

Date: Tuesday, Dec. 5

Source: Ken Rosenthal, The Athletic and Jeff Passan, ESPN

Veteran relievers Kirby Yates and Chris Devenski know where they'll be pitching in 2024, according to reports Tuesday.
</item 190>

<item 191>
Unraveling Potential Reasons Why the Dodgers May Not Pursue Shohei Ohtani and Mike Trout in Free Agency Despite Their Availability (Essentially Sports,
2023-11-18T21:21:03+00:00)
He still has a lot left to give to the diamond for approximately 6 more years. If the Dodgers have the chance to draft them, should they go with Ohtani, Trout,
both, or neither? Let us know your opinions in the comment box.

Watch This Story: Shohei Ohtani’s Two-Way Dream: Before Injury, He Always Wanted Both!
</item 191>

<item 192>
MLB Winter Meetings tracker: Live updates on news, rumors, signings and trades for 2023 free agency (Sporting News, 2023-12-03T23:24:00+00:00)
6

Source: Jon Heyman, New York Post

Corbin Burnes has been named as one of the top trade candidates in the offseason, and it's looking increasingly plausible he might be dealt. NY Post's Jon
Heyman reported one rival believes there's "a decent chance" Burnes is traded this winter. The 2021 NL Cy Young winner is a free agent after the 2024 season,
and could be one of the most expensive pitchers to sign.

Marlins 'listening' to offers on young pitchers

Date: Wednesday, Dec. 6

Source: Jon Heyman, New York Post

Miami made a run to the postseason last year on the strength of its young pitching. And there's a chance the Marlins might now look to part with some of that
depth to improve other areas of need.
</item 192>

<item 193>
NFL awards odds: Six longshots bettors should consider for MVP, OPOY, DPOY and more (Sporting News, 2023-12-05T20:45:25+00:00)
So, keep your bets small, or use a bonus bet (if you have one available), on longshots. If they do go on to win, smile all the way to the bank while you tell
everyone, "I told you so."

RELATED: Best NFL Betting sites | How to bet on the NFL

NFL MVP

Current favorite(s): Brock Purdy , Dak Prescott , Jalen Hurts

, Dak Prescott , Jalen Hurts Longshot(s): C.J. Stroud , Jared Goff

The MVP often ends up being someone, typically the quarterback, from one of the top-seeded teams. Hence, Brock Purdy, Dak Prescott and Jalen Hurts sit atop
betting boards after Week 13.

But, by that logic, Jared Goff should be in the conversation. He has played well this season — his Lions are 9-3, poised to win the NFC South and in contention
for the No. 1 seed in the conference.
</item 193>

<item 194>
Top 25 MLB offseason trade candidates (Yardbarker, 2023-11-13T23:16:32+00:00)
If they made him available — and he’s already surfaced in rumors — Glasnow would be a very appealing target. He was quite good this year, working to a 3.53 ERA
while striking out more than a third of opponents over 21 starts. An oblique strain cost him the first two months of the season, but he avoided the injured list
thereafter.

He’s a year away from free agency, making another extension with Tampa Bay appear unlikely. Yet dealing him would represent a tough blow to the Rays’ chances of
competing in 2024. They’re already down Shane McClanahan for the entire season and will be without Jeffrey Springs and Drew Rasmussen for at least a good
portion of the year.

While they’d likely bring back some kind of MLB help as part of a Glasnow trade return, the rotation depth could be a problem.

6. Dylan Cease, SP, White Sox

Cease had a disappointing follow-up to his Cy Young runner-up campaign. He allowed a 4.58 ERA over 177 innings this past season.
</item 194>

<item 195>
49ers cap space 2024: Why Chase Young trade may not be a pure rental for San Francisco (Sporting News, 2023-10-31T22:22:43+00:00)
2 pick, Nick Bosa.

Young should provide a boost to a 49ers defense that ranks just 22nd this season in sacks per game at 2.3. But many are wondering whether Young will end up
being a rental for the 49ers or more of a long-term investment.

That will all depend on how San Francisco manages its salary cap in 2024.

MORE DEADLINE: Live tracker | Grading every trade

On the surface, it may look hard for the 49ers to re-sign Young long-term; in reality, the team has more flexibility to do so than it would initially appear.
Here's why.

49ers cap space 2024

As it stands, the 49ers don't project to have much cap space in 2024. In fact, OverTheCap lists San Francisco as having just $1,479,772 in available space. That
is good for the seventh-least in the NFL.
</item 195>

<item 196>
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
</item 196>

<item 197>
NFL awards odds: Six longshots bettors should consider for MVP, OPOY, DPOY and more (Sporting News, 2023-12-05T20:45:25+00:00)
1 seed in the conference.

Compared to the 49ers, Cowboys and Eagles, Goff and the Lions may have the easiest schedule to finish the season.

But bettors should also pay attention to C.J. Stroud. He leads the league in passing yards, is one of four quarterbacks eho have started the whole season with a
passer rating over 100, and his touchdown to interception ratio is the best in the NFL (4 to 1)

As for the value of his play, Stroud has taken one of the worst teams in the NFL (11 total wins the last three seasons) and turned it into a playoff contender
and potential division champion.

Offensive Player of the Year

Current favorite: Tyreek Hill

Longshot: CeeDee Lamb

There's a good reason why Tyreek Hill is such a heavy favorite to win OPOY. The Dolphins wide receiver is on track to become the first player with 2,000-plus
receiving yards in a single season.
</item 197>

<item 198>
MLB free agency tracker: Live updates on news, rumors, signings and trades after 2023 Winter Meetings (Sporting News, 2023-12-23T23:54:00+00:00)
The deal includes an additional $800,000 in incentives.

Tellez hit 35 home runs as a centerpiece of the Brewers' lineup in 2022, but he took a significant step back in 2023 after starting the season on a roll.
Between first base and the DH role, however, the Pirates figure to give Tellez near-everyday playing time in hopes his power bat finds its form.

Giants, Jung-Hoo Lee agree to six-year deal

Date: Tuesday, Dec. 12

Source: Jon Heyman, New York Post

The Giants have struggled to land big-name free agents over the last two offseasons, but they reeled in a pretty significant fish on Tuesday by inking Korean
outfielder Jung-Hoo Lee to a six-year, $113M contract. Lee can opt out after 2027.

Lee is just 25 and was an on-base machine in Korea, batting .340 in his KBO career.
</item 198>

<item 199>
Amidst Managerial Shake-Ups, These 5 MLB Teams Are Looking for a New Leader: Who Are the Top Candidates? (Essentially Sports, 2023-10-30T22:30:39+00:00)
A once in a lifetime opportunity. On the flip side, if they lose Ohtani, the roster would need a solid revamp. Not to mention the Angles are infamous for their
below-par farm system and playoff drought spanning 9 seasons.

With that out in the open, what are the possible options for the Halos? Ray Montgomery could be an option, considering that he began his tenure with the Angels.
Walt Weiss could potentially be a decent fit, too. Weiss has been a part of a successful team in the Atlanta Braves recently, having been their bench coach
since before the 2018 season. Additionally, among other options are Ron Washington and Clayton McCullough. Though these options are open, no solid information
has been revealed yet as to who would fill up the position.

Moving On To The Houston Astros

After his fourth season with the Astros and his 26th big league managerial season, Dusty Baker announced his retirement last week.
</item 199>

<item 200>
Shohei Ohtani rumors tracker: Latest news, updates on free agent's MLB future (Sporting News, 2023-11-27T21:20:11+00:00)
Passan wrote a piece about 10 teams to watch the rest of the offseason, and he threw this little note in the section about the Red Sox, and how they needed to
sign Yoshinobu Yamamoto.

Boston's bats are good, or good enough at least, to avoid having to spend like mad in a down year for free agent hitters -- unless, of course, it's for Ohtani,
who has an affinity for Boston. If the Red Sox don't hit that jackpot, they're backfilled nicely with a system that includes outfielder Roman Anthony, shortstop
Marcelo Mayer and catcher Kyle Teel, among the best trios of offensive prospects in baseball.

It's cool when the best player in the world is a free agent and has an "affinity" for your town.

'Money's great, but winning's better'

Date: Nov.
</item 200>
=== END ITEM id=7c506e886c922f97 ===
