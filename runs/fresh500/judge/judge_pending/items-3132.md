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

=== ITEM id=6c63774609cca086 ===
Gold sentences and facts:
Sentence 0: The Qatari banker’s patience finally snapped and his withdrawal from the bidding process at the end of last week has left the pathway clear for Ratcliffe to complete what he has always viewed as his dream purchase.
  Fact 0.0: The Qatari banker's patience finally snapped
  Fact 0.1: The Qatari banker withdrew from the bidding process at the end of last week
  Fact 0.2: The Qatari banker's withdrawal left the pathway clear for Ratcliffe to complete his dream purchase
  Fact 0.3: Ratcliffe has always viewed this purchase as his dream purchase
Sentence 1: Manchester United are out of Europe altogether after a limp display against Bayern at Old Trafford, where Kingsley Coman sealed a 1-0 win for Thomas Tuchel's side.
  Fact 1.0: Manchester United are out of Europe altogether
  Fact 1.1: Manchester United gave a limp display against Bayern at Old Trafford
  Fact 1.2: Bayern played Manchester United at Old Trafford
  Fact 1.3: Kingsley Coman sealed a 1-0 win for Thomas Tuchel's side

Retrieved items:
<item 1>
From Ten Hag’s future to a leaking roof: Ratcliffe’s Manchester United in-tray (The Guardian, 2023-12-25T10:00:20+00:00)
Photograph: Michael Regan/Getty Images

Ensuring a working relationship with the Glazers

For paying an overpriced £1.3bn for his 25% Ratcliffe obtains a major element of control but still the Glazers remain majority owners. The 71-year-old oversees
football policy but these do not exist in a vacuum given that the commercial side affects this and vice versa. Ratcliffe accepts Manchester United have an
impressive revenue-based model that makes the club akin to a cash machine but he is not enamoured of how the money generated is invested – primarily in the
squad. What happens then, for example, if Ten Hag wants a new midfield ace, Ratcliffe agrees but the Glazers cite a downturn in income and thus seek to block
the signing?
</item 1>

<item 2>
Champions League permutations, scenarios: What teams need to qualify from groups for 2023/24 Round of 16 stage (Sporting News, 2023-12-12T21:28:00+00:00)
19 Young Boys 1-3 RB Leipzig Sept. 19 Man City 3-1 Red Star Belgrade Oct. 4 RB Leipzig 1-3 Man City Oct. 4 Red Star Belgrade 2-2 Young Boys Oct. 25 RB Leipzig
3-1 Red Star Belgrade Oct. 25 Young Boys 1-3 Man City Nov. 7 Man City 3-0 Young Boys Nov. 7 Red Star Belgrade 1-2 RB Leipzig Nov. 28 Man City 3-2 RB Leipzig
Nov. 28 Young Boys 2-0 Red Star Belgrade Dec. 13 RB Leipzig 2-1 Young Boys Dec. 13 Red Star Belgrade 2-3 Man City

Group H

Team GP W D L GD P 1. Barcelona (Q) 6 4 0 2 +6 12 2.
</item 2>

<item 3>
Champions League permutations, scenarios: What teams need to qualify from groups for 2023/24 Round of 16 stage (Sporting News, 2023-12-12T21:28:00+00:00)
Galatasaray knew that if they beat Copenhagen at Parken they would go through but Lukas Lerager scored the only goal in a 1-0 win for the hosts

Manchester United are out of Europe altogether after a limp display against Bayern at Old Trafford, where Kingsley Coman sealed a 1-0 win for Thomas Tuchel's
side.

Results

Date Fixture/Result Sept. 20 Galatasaray 2-2 FC Copenhagen Sept. 20 Bayern Munich 4-3 Manchester United Oct. 3 Manchester United 2-3 Galatasaray Oct. 3 FC
Copenhagen 1-2 Bayern Munich Oct. 24 Galatasaray 1-3 Bayern Munich Oct. 24 Manchester United 1-0 FC Copenhagen Nov. 8 Bayern Munich 2-1 Galatasaray Nov. 8 FC
Copenhagen 4-3 Manchester United Nov. 29 Galatasaray 3-3 Manchester United Nov.
</item 3>

<item 4>
Liverpool enjoy home comforts but Dyche’s Everton offer derby danger | Andy Hunter (The Guardian, 2023-10-20T21:30:28+00:00)
Three points off the top, three goals scored in every Premier League home game, a 100% record in all competitions at Anfield, cruising through the Europa League
group stage and individuals shining; it is fair to say Liverpool have surpassed the pre-season expectations of a new-look team. It is not unreasonable of Jürgen
Klopp, however, to expect much more as the season develops.

“You saw so many teams here growing in the direction we wanted and all became better step by step or the manager had to go,” said Klopp on the demands of his
particular job. “We will try together to get better step by step and show our real face more often than not.”

The 243rd edition of the most played derby in English football offers an ideal opportunity for Liverpool to grant Klopp’s request given the one-sided nature of
the fixture on his watch, regardless of another early kick-off after an international break playing havoc with preparations.
</item 4>

<item 5>
Another cruel comeback sees Newcastle perish in group of death (The Independent - Sports, 2023-12-13T22:16:07+00:00)
Newcastle failed to clear as the ball ricocheted around their box before Olivier Giroud found Pulisic to poke in a shot. The American had been a target for
Newcastle last January; how they must now regret the fact he joined Milan in the summer.

Then, with 11 minutes remaining, Rafael Leao sprinted clear and shot against the post. If this had threatened to be the derby of the depleted, Milan had Leao
back for the first time in a month. Newcastle had Callum Wilson able to start, but their goal came from a less regular source, with a thunderbolt from
Joelinton.

Joelinton thumped home Newcastle’s goal (Reuters)

One of the great success stories of Howe’s reign, the misfit forward who was reinvented as a talismanic midfielder gave Newcastle a deserved lead. Joelinton’s
rasping, rising shot from the edge of the box flew past Mike Maignan. He had taken Miguel Almiron’s pass and teed himself up.
</item 5>

<item 6>
From Ten Hag’s future to a leaking roof: Ratcliffe’s Manchester United in-tray (The Guardian, 2023-12-25T10:00:20+00:00)
All three players left Nice this summer. Newcastle’s sporting director, Dan Ashworth, and Paul Mitchell, Monaco’s sporting director until March, are among those
mentioned in dispatches as a potential Murtough replacement.

Can any CEO make United a best-in-class elite club again?

Blanc, who has an MBA from Harvard, is billed as the “Lionel Messi of business” by Nice’s chief executive, Fabrice Bocquet. At 60 years old Blanc has been the
Juventus CEO and president, CEO at Paris Saint‑Germain and French Tennis, and the executive overseeing the Tour de France. But once he or whoever becomes
Arnold’s successor is in place, it will dawn rapidly that United are a one-off hydra-headed beast of a club which is treacherously difficult to control. And
there is this, too: across town Manchester City have accrued six championships since United’s last in 2013 and boast a commercial operation that leaves
Ratcliffe’s new concern light years behind.
</item 6>

<item 7>
Paul Mitchell signed Tottenham and Chelsea superstars, fell out with Daniel Levy and has tailor-made plan for Manchester United (TalkSport,
2023-10-16T21:00:00+00:00)
Jim Ratcliffe’s move to Monaco in 2020 may have been bad news for the British taxpayer, but not for Manchester United fans.

The chemical billionaire looks set to buy a 25 per cent stake in the Premier League giants after fellow bidder, Sheikh Jassim, withdrew his offer.

6 Ratcliffe could still have a big say at United Credit: getty

6 His wisest move could be to land his old neighbour Mitchell

That news hasn’t been too warmly welcomed by United supporters, who would still have to put up with the hugely unpopular Glazer family in control of the club.

It could, though, mean some sort of progress, if the Manchester born Ratcliffe follows through with his vision to revolutionise the club.

Should Ratcliffe come in, talkSPORT understands that he would take charge of footballing matters, something the Glazers have been accused of having little to no
interest in.
</item 7>

<item 8>
Man United next manager: Assessing candidates to replace Erik ten Hag if Red Devils sack Dutch boss (Sporting News, 2023-12-13T20:52:15+00:00)
Indeed, Ratcliffe wants United back at "the very top of world football".

The Sporting News has laid out all the options should Man United move on from Ten Hag and look for a new beginning, in the hopes of salvaging the 2023/24
season.

MORE: How Man United produced their worst Champions League group stage in 18 years

Man United next manager: Assessing candidates to replace Erik ten Hag

If Manchester United decide to pull the plug on Erik ten Hag's managerial tenure at Old Trafford, there aren't any perfect options for his replacement.

That allows us to speculate some as to who could slot in as the next man hoping to take United back to former glories, which still evade the club since the
departure of Sir Alex Ferguson over a decade ago.

Zinedine Zidane

The former Real Madrid manager has been out of work since departing the Spanish club in 2021, clearly waiting for the right position to open up.
</item 8>

<item 9>
Liverpool enjoy home comforts but Dyche’s Everton offer derby danger | Andy Hunter (The Guardian, 2023-10-20T21:30:28+00:00)
Mohamed Salah has scored or assisted in 14 consecutive Premier League matches and Liverpool could emulate their predecessors from 1980-81 by scoring three or
more goals in the opening four home league games. Stopping goals has been the problem, with Liverpool conceding first and cheaply on occasions. Klopp insists he
has not built another formidable attack at the expense of a resilient defence; it is just another step Liverpool have to make.

skip past newsletter promotion Sign up to Football Daily Free daily newsletter Kick off your evenings with the Guardian's take on the world of football Privacy
Notice: Newsletters may contain info about charities, online ads, and content funded by outside parties. For more information see our Newsletters may contain
info about charities, online ads, and content funded by outside parties. For more information see our Privacy Policy . We use Google reCaptcha to protect our
website and the Google Privacy Policy and Terms of Service apply.
</item 9>

<item 10>
Erik ten Hag could pay the price for Manchester United’s incompetent Champions League campaign (The Independent - Sports, 2023-12-12T22:36:20+00:00)
The England captain is the forward United neglected to bid for in the summer. The one they did buy, Hojlund, has at least struck in the Champions League but in
domestic competitions he has been outscored 18-0 by Kane.

Yet a rookie centre-forward is not the culprit in chief. For Ten Hag, this has been a chastening setback; with Sir Jim Ratcliffe set to finalise his investment,
with United listing in the Premier League, the chances are the Dutchman has managed them in the Champions League for the last time.

Go back four years and it required a 96th minute goal by Lucas Moura to stop him from reaching the final. Now the less heralded Lukas Lerager signalled United’s
demise, putting Copenhagen ahead against Galatasaray when United needed a draw to preserve their own chances of qualification; that, and a victory over Bayern.
</item 10>

<item 11>
Champions League permutations, scenarios: What teams need to qualify from groups for 2023/24 Round of 16 stage (Sporting News, 2023-12-12T21:28:00+00:00)
Benfica 6 1 1 4 -4 4 4. RB Salzburg 6 1 1 4 -4 4

Real Sociedad and Inter Milan dominated Group D and could not be separated as they shared a 0-0 draw at San Siro. That left the Basque side top of the pile on
goal difference.

Salzburg had their Europea League destiny in their own hands but crashed out as an Angel Di Maria-inspired Benfica ran out 3-1 winners in Austria. Roger
Schmidt's side progressed on goals scored, with Arthur Cabral's stoppage-time strike proving decisive

Results

Date Fixture/Result Sept. 20 Real Sociedad 1-1 Inter Milan Sept. 20 Benfica 0-2 RB Salzburg Oct. 3 RB Salzburg 0-2 Real Sociedad Oct. 3 Inter Milan 1-0 Benfica
Oct.
</item 11>

<item 12>
From Ten Hag’s future to a leaking roof: Ratcliffe’s Manchester United in-tray (The Guardian, 2023-12-25T10:00:20+00:00)
Some inside the club believe Murtough will either be moved sideways or follow Arnold through the exit door. Ratcliffe might have signalled his assessment of him
when, during a March tour of the club, he questioned the signing of a 30-year-old Casemiro on a four‑year deal worth about £350,000 a week. Murtough, whose
football department has a transfer veto, and Ten Hag, who has the same, were responsible for the Brazilian’s signing. The word is that Murtough, present when
Ratcliffe raised this, was hardly impressed. Particularly as Nice, the French club owned by Ratcliffe, recruited Aaron Ramsey, Kasper Schmeichel and Ross
Barkley as part of the nine signings in the same summer Casemiro joined United. Schmeichel was 35 and signed a three-year contract in a £1m transfer from
Leicester; Ramsey, then 31, and Barkley, then 28, came on frees and were given one-year deals.
</item 12>

<item 13>
European roundup: Bellingham helps Real Madrid go top while Bayern draw (The Guardian, 2023-09-30T21:17:47+00:00)
Martínez then got his second goal after 77 minutes when he confidently finished a pass from Nicolò Barella with a first-time strike.

Martínez completed his hat-trick from the penalty spot with five minutes remaining after Matteo Lovato pulled Thuram’s shirt. He concluded the evening by
converting Carlos Augusto’s cross from 10 yards out.

Inter lead Serie A with 18 points, the same as their neighbours, Milan, who had briefly topped the table earlier in the day after beating Lazio 2-0 thanks to
second-half goals from Christian Pulisic and Noah Okafor. Rafael Leão played a vital role in both goals, with the 24-year-old Portugal international providing
two assists in a menacing display.

Quick Guide How do I sign up for sport breaking news alerts? Show Download the Guardian app from the iOS App Store on iPhone or the Google Play store on Android
by searching for 'The Guardian'.

If you already have the Guardian app, make sure you’re on the most recent version.
</item 13>

<item 14>
Salah seals emphatic Europa League win for Liverpool against Toulouse (The Guardian, 2023-10-26T21:00:42+00:00)
Jürgen Klopp’s prediction that Liverpool would not “fly” through the Europa League group stage amounts to their only mis-step so far. Qualification for the
knockout phase is already close at hand with the procession continuing against Toulouse.

Klopp could ring the changes before Nottingham Forest’s Premier League visit on Sunday, give a full debut to 19-year-old left-back Luke Chambers, first
Liverpool outings to Calum Scanlon and James McConnell, and still enjoy a fluent, dominant display. It was polished by goals from Diogo Jota, Wataru Endo,
Darwin Núñez, the highly impressive Ryan Gravenberch and Mohamed Salah. Salah’s strike with the final kick of the game was his 43rd European goal for Liverpool
and took him above Thierry Henry as the most prolific goalscorer for an English club in European competition.
</item 14>

<item 15>
Paul Mitchell signed Tottenham and Chelsea superstars, fell out with Daniel Levy and has tailor-made plan for Manchester United (TalkSport,
2023-10-16T21:00:00+00:00)
Two years later he joined Southampton in the same role, and that’s where he really began to show off, landing the Saints a number of players who would not only
go on to become Champions League regulars, but make the club a fortune and ensure a Premier League best finish.

Showcasing his skills in casting his scouting net far and wide, Sadio Mane, Dusan Tadic, Graziano Pelle, Dejan Lovren and Victor Wanyama all went on to secure
Southampton a bright future, and Mitchell a promotion to Tottenham in 2014.

6 Mane was one of Mitchell's early successes

6 But there's been many more Credit: Getty

The north London side had just unsuccessfully splurged their world record £85million from Real Madrid for Gareth Bale, and it looked like Mitchell couldn’t have
picked a worse time.
</item 15>

<item 16>
Leaky defence ‘isn’t good enough’ and ‘scars’ grow from throwing away leads – It’s all going wrong for Manchester United in Europe (TalkSport,
2023-11-29T23:40:49+00:00)
They're easy saves and he's cost his team.

"If Onana doesn't make those two mistakes, I think United go on to win 4-1.

"He's so laid back on the ball that he can't switch on, he's late to dive for the free-kicks."

4 United now face a huge task in their hope of reaching the last 16 Credit: AFP

United's 12 goals in the group stage is the fifth highest tally out of any club but their defensive woes have been their downfall, and former defender Rio
Ferdinand cites a lack of balance as to why.

The 2007/08 Champions League winner with Man United said: "I think they've got to look at themselves.

"You can't go into a Champions League campaign and score nine goals in three away games and have one point at the end of it. I think that shows you that there's
a lack of balance in the team at the moment.
</item 16>

<item 17>
Chicago Fire vs Inter Miami live score, result, updates, highlights from Lionel Messi in MLS match (Sporting News, 2023-10-04T23:33:00+00:00)
Additionally, the New York Red Bulls are beating Eastern Conference leaders FC Cincinnati 2-0, a shocking result that has the Red Bulls, for the moment, jump
above Chicago into 11th on 37 points.

This is our kind of party 🥳@Audi I #RBNY pic.twitter.com/252EosDLp2 — New York Red Bulls (@NewYorkRedBulls) October 5, 2023

25 mins to kickoff: While much of the focus has been on Inter Miami, the Chicago Fire are fighting for a playoff spot too. They sit 11th in the table, and could
jump into a postseason position with a victory tonight. A draw could do the trick too if they get help from outside.

“These are the best games to play all the time,” Chicago Fire star Xherdan Shaqiri said Monday in his media availability. “As a player, you want these kinds of
final games and to play for something.
</item 17>

<item 18>
Salah seals emphatic Europa League win for Liverpool against Toulouse (The Guardian, 2023-10-26T21:00:42+00:00)
Leon Bailey and Youri Tielemans – his first for Villa – put them in control in AZ Stadium after less than 25 minutes. Vangelis Pavlidis wasted the hosts' best
chances but Watkins and John McGinn added more goals after the break in the Netherlands before Ibrahim Sadiq grabbed a consolation. It was the second time in
two games Villa had scored four after their 4-1 Premier League win over West Ham on Sunday. Ki Klaksvik became the first Faroe Islands club to win in the group
stages of a European competition with a stunning 3-0 success againt Olimpija Ljubljana. Rene Joensen, Pall Klettskard and Jakup Andreasen were the heroes at at
the 6,500 capacity Torsvollur national stadium.
</item 18>

<item 19>
Inside the Man United takeover and it’s anything but smooth sailing for Sir Jim Ratcliffe as he seeks board vote (TalkSport, 2023-10-18T21:30:00+00:00)
5 Ratcliffe already owns Nice in France and Lausanne in Switzerland Credit: AFP

Initially it was hoped the bidding process would be concluded in time for the summer transfer window, but the longer it dragged on, prompting several
large-scale protests from United fans, the more apparent it became that Joel and Avram were reluctant sellers, as revealed by talkSPORT in March.

Sheikh Jassim’s public statement promising to restore United ‘to former glories’ was also seen as thinly-veiled swipe at the Glazers, which did not help his
negotiating hand.

The Qatari banker’s patience finally snapped and his withdrawal from the bidding process at the end of last week has left the pathway clear for Ratcliffe to
complete what he has always viewed as his dream purchase.

WHAT ARE THE NEXT STEPS FOR RATCLIFFE?

talkSPORT understands Ratcliffe, having originally wanted a much larger up-front stake, has an agreement in principle to buy a 25 per cent share in United.
</item 19>

<item 20>
Leaky defence ‘isn’t good enough’ and ‘scars’ grow from throwing away leads – It’s all going wrong for Manchester United in Europe (TalkSport,
2023-11-29T23:40:49+00:00)
United now have to beat Bayern Munich and hope Galatasaray draw with FC Copenhagen on the final matchday to progress, and it's the third time in the Champions
League this season that they have been in a winning position and then failed to emerge victorious.

Eight points have been dropped when they've been in the lead, and no other team has suffered a worse fate this term.

Captain Fernandes appears to be fed up of their inability to hold onto results as he told TNT Sports: "Every time we concede a goal we had many chances to score
again.

"I think at the end of the game we had like four chances to score a goal but we have to get our heads up and understand that sometimes it's about finding
another pass, finding the player that is free.

"Trying to get the best one in the best position and take the chance ourselves, we have to look for the team first and after, for ourselves."
</item 20>

<item 21>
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
</item 21>

<item 22>
Inter Miami season tickets: Lionel Messi demand causes 2024 prices soar to most expensive in world (Sporting News, 2023-10-04T22:12:56+00:00)
The most expensive premium packages at Inter Miami in 2024, which will run supporters over $45,000, dwarf any of the most luxurious tickets in the Premier
League. The most expensive season ticket in the EPL can be found at Fulham, where the Craven Cottage luxury booths are valued at $3,620. Barcelona's most
expensive season ticket is $1,826 for the full year.

The National Football League (NFL), the most popular sport in the United States by a massive margin, boasted an average ticket price of $112 in 2022, while the
average NBA ticket price was $94 that year.

These prices also dwarf many other clubs in Major League Soccer. Orlando City SC, one of Inter Miami's chief in-state rivals, have their cheapest season ticket
available for just $324 in 2024, over half the cost of any Inter Miami season ticket, while their most expensive premium ticket costs $2,898.
</item 22>

<item 23>
Champions League permutations, scenarios: What teams need to qualify from groups for 2023/24 Round of 16 stage (Sporting News, 2023-12-12T21:28:00+00:00)
The UEFA Champions League has reached the end of its group stage, with 16 precious places in the first knockout round now claimed.

Manchester City are looking to go back-to-back after their triumph in last season's Champions League, potentially becoming the first English club since
Nottingham Forest in 1980 to successfully defend the trophy.

The likes of Bayern Munich, Real Madrid and Barcelona have also enjoyed strong group-stage campaigns and will surely be in the mix towards the sharp end of the
competition. Atletico Madrid and Real Sociedad will complete the Spanish contingent in the next round.

Manchester United and Newcastle United will play no further part in Europe, though, having been eliminated by finishing bottom of their groups. Paris
Saint-Germain will be in the Round of 16, though.

The Sporting News reviews the group stage ahead of its final match night and examines what teams from each group need to qualify for the Round of 16.
</item 23>

<item 24>
Manchester United face Galatasaray with high hopes but bad memories (The Guardian, 2023-11-27T22:30:42+00:00)
United have done little learning in recent times, repeating the same failures in Europe’s elite competition. It would not be a disgrace to lose against a good
Galatasaray team, especially given Erik ten Hag is missing key players, but if the worst does happen, everyone will need to come out of the experience stronger.
Regardless of the result, it should be a night of education when it comes to the demands of the Champions League.

Six of United’s squad that failed in 1993 went on to win the competition six years later. “It did galvanise us,” says Mike Phelan, who started in central
midfield 30 years ago. “Winning the Cup Winners’ Cup took us to another level and we felt pretty comfortable with each other and felt we could develop into a
serious team, and I think going into the Champions League was one of those moments where we expected to do well – the experiences along the way were great and
took us to the next level further down the line.
</item 24>

<item 25>
Champions League permutations, scenarios: What teams need to qualify from groups for 2023/24 Round of 16 stage (Sporting News, 2023-12-12T21:28:00+00:00)
Results

Date Fixture/Result Sept. 20 Real Madrid 1-0 Union Berlin Sept. 20 Braga 1-2 Napoli Oct. 3 Union Berlin 2-3 Braga Oct. 3 Napoli 2-3 Real Madrid Oct. 24 Braga
1-2 Real Madrid Oct. 24 Union Berlin 0-1 Napoli Nov. 8 Napoli 1-1 Union Berlin Nov. 8 Real Madrid 3-0 Braga Nov. 29 Real Madrid 4-2 Napoli Nov. 29 Braga 1-1
Union Berlin Dec. 12 Napoli 2-0 Braga Dec. 12 Union Berlin 2-3 Real Madrid

Group D

Team GP W D L GD P 1. Real Sociedad (Q) 6 3 3 0 +5 12 2. Inter Milan (Q) 6 3 3 0 +3 12 3.
</item 25>

<item 26>
European football: Eintracht Frankfurt hit Bayern for five in famous thrashing (The Guardian, 2023-12-09T20:46:25+00:00)
A stunning goal from Real Betis’s Aitor Ruibal cancelled out Jude Bellingham’s strike for Real Madrid early in the second half to earn the home side a 1-1 draw
in La Liga. Real Madrid remain top of the table with 39 points, one ahead of Girona, who visit third-placed Barcelona on Sunday.

Real Betis’s Aitor Ruibal (centre) celebrates after scoring the equaliser against Real Madrid. Photograph: Jose Breton/AP

Bellingham gave the visitors the lead with a fine low finish after Brahim Díaz’s brilliant chipped pass on the edge of the box eight minutes after half-time.
The English midfielder reached 15 goals in 17 games across all competitions this season.

Betis bounced back in the 66th minute when Ruibal equalised with a long-range rocket into the far corner.
</item 26>

<item 27>
Chelsea secure last-eight spot after Raheem Sterling sinks Blackburn (The Guardian, 2023-11-01T22:03:18+00:00)
Almost 15 minutes had passed by the time Fernández had Chelsea’s first effort of the second half. Palmer came closer from a tight angle but, having cleared the
ensuing corner, Blackburn shot themselves in the foot as they tried to play out. Brittain’s pass was intercepted by Palmer and Sterling curled home from the
edge of the area to give Pochettino some welcome breathing space. Jackson should have made it even more comfortable but blazed over from close range before the
post denied the outstanding Palmer a goal with a deflected shot.

Sterling could and probably should have added to his tally after finding space in behind Blackburn’s defence on more than one occasion in the closing stages.
But it was Palmer who was afforded a standing ovation when he was withdrawn at the end as Chelsea’s supporters celebrated only their fourth home win of the
season – three of them in this competition.
</item 27>

<item 28>
Chelsea secure last-eight spot after Raheem Sterling sinks Blackburn (The Guardian, 2023-11-01T22:03:18+00:00)
For more information see our Newsletters may contain info about charities, online ads, and content funded by outside parties. For more information see our
Privacy Policy . We use Google reCaptcha to protect our website and the Google Privacy Policy and Terms of Service apply. after newsletter promotion

But the Swedish goalkeeper was at fault when Chelsea finally found the goal they were looking for, palming Gallagher’s cross after he had combined with Palmer
straight to the feet of Badiashile and he calmly sidefooted home.

Blackburn’s supporters then felt aggrieved when a Callum Brittain cross struck Gallagher’s trailing arm but once again Robinson waved away strong appeals for a
penalty.

The visitors showed they had no intention of surrendering without a fight when Harry Leonard caught Axel Disasi napping and raced onto a long ball at the start
of the second half, only to curl his shot wide of the post. Not for the first time, Robert Sánchez was then far too casual as the Chelsea goalkeeper’s pass was
almost intercepted.
</item 28>

<item 29>
Chelsea secure last-eight spot after Raheem Sterling sinks Blackburn (The Guardian, 2023-11-01T22:03:18+00:00)
“We should be proud of this performance.”

Blackburn certainly managed to cause problems for Chelsea even after the hosts made their intentions clear straight from the kick-off when Nicolas Jackson
forced a corner when his shot was blocked. Travis was very lucky not to concede a penalty when he slid in against Sterling after 10 minutes, with no VAR to
overrule what looked like a clear and obvious error from the referee Tim Robinson.

It took a good save from Leopold Wahlstedt to deny James but Blackburn then enjoyed a good period of possession in their opponents’ half. James was inches away
from breaking the deadlock midway through the first half but his shot just eluded the far post before Enzo Fernández forced Wahlstedt to palm away his effort
soon afterwards.

skip past newsletter promotion Sign up to Football Daily Free daily newsletter Kick off your evenings with the Guardian's take on the world of football Privacy
Notice: Newsletters may contain info about charities, online ads, and content funded by outside parties.
</item 29>

<item 30>
Champions League permutations, scenarios: What teams need to qualify from groups for 2023/24 Round of 16 stage (Sporting News, 2023-12-12T21:28:00+00:00)
MORE: Champions League Round of 16 schedule, draw & qualified teams

Champions League permutations, scenarios: What teams needed to qualify

Group A

Team GP W D L GD P Bayern Munich (Q) 6 5 0 0 +6 16 Copenhagen (Q) 6 2 2 2 0 8 Galatasaray 6 1 2 3 -3 5 Manchester United 6 1 1 4 -3 4

Bayern Munich coasted into the knockout rounds but Copenhagen, Galatasaray and Manchester United all entered the final matchweek with a chance of joining the
Bundesliga giants.
</item 30>

<item 31>
Champions League permutations, scenarios: What teams need to qualify from groups for 2023/24 Round of 16 stage (Sporting News, 2023-12-12T21:28:00+00:00)
7 Shakhtar Donetsk 1-0 Barcelona Nov. 7 Porto 2-0 Antwerp Nov. 28 Shakhtar Donetsk 1-0 Antwerp Nov. 28 Barcelona 2-1 Porto Dec. 13 Antwerp 3-2 Barcelona Dec. 13
Porto 5-3 Shakhtar Donetsk

Champions League Round of 16 lineup: Which teams have qualified?

The following teams are qualified for the Champions League Round of 16:

Bayern Munich, Real Madrid, Real Sociedad, Inter Milan, Manchester City, RB Leipzig, Atletico Madrid, Lazio, Borussia Dortmund, Barcelona, Arsenal, PSV, PSG,
Porto, Copenhagen, Napoli

When is the Champions League Round of 16 draw?

The draw for the Round of 16 will be made in Nyon, Switzerland at UEFA's headquarters on Monday, December 18, 2023 at 12 noon CET (6 a.m. ET).
</item 31>

<item 32>
Chelsea and England star Cole Palmer: ‘The most annoying thing about moving down south? The traffic’ (The Independent - Sports, 2023-11-15T22:32:05+00:00)
“I was always breaking her pipes,” he recalled. He has come a long way since then; particularly in 2023. “Yeah, it’s been crazy,” he said. “The changes have
happened so fast. From winning the Euros to signing for Chelsea then getting signed up here.”

Palmer chats with Arsenal winger Bukayo Saka (The FA/Getty)

His part in England Under-21s’ European Championship win may have caught Gareth Southgate’s eye. His immediate decision was whether he had done enough to
impress Pep Guardiola. There had been interest in taking him on loan, from Brighton and Burnley and RB Leipzig. City decided that he could only leave on a
permanent deal and Chelsea forked out £42.5m. “Who knows what would have happened if I had stayed?” Palmer mused. “Maybe I would have played more, maybe not.
But I think the decision to go to Chelsea so far is paying off.”

That is an understatement.
</item 32>

<item 33>
Champions League permutations, scenarios: What teams need to qualify from groups for 2023/24 Round of 16 stage (Sporting News, 2023-12-12T21:28:00+00:00)
28 PSG 1-1 Newcastle Nov. 28 Milan 1-3 Dortmund Dec. 13 Dortmund 1-1 PSG Dec. 13 Newcastle 1-2 Milan

Group G

Team GP W D L GD P 1. Man City (Q) 6 6 0 0 +11 18 2. RB Leipzig (Q) 6 4 0 2 +3 12 3. Young Boys 6 1 1 4 -6 4 4. Red Star Belgrade 6 0 1 5 -8 1

Manchester City and RB Leipzig confirmed their knockout places after four games played and City's 3-2 comeback win over the Bundesliga team on November 28
clinched top spot in Group G for Pep Guardiola. Young Boys drop into the Europa League.

Results

Date Fixture/Result Sept. 19 Young Boys 1-3 RB Leipzig Sept.
</item 33>

<item 34>
Man United next manager: Assessing candidates to replace Erik ten Hag if Red Devils sack Dutch boss (Sporting News, 2023-12-13T20:52:15+00:00)
It is a global context." Does he still feel the same way?

Graham Potter

While Potter's time at Chelsea crashed and burned, many still rate the former Brighton & Hove Albion boss highly and he could be in line for a project job such
as this. Indeed, there have previously been rumours that Sir Jim Ratcliffe, the INEOS founder on the brink of purchasing a 25 per cent stake in United, would
like Potter at the club. He has been out of work since his Blues tenure came to a close back in April, but it would be a hard sell to fans after his time with
the London club went so poorly.

Roberto De Zerbi

One of the fastest rising managers in the game, Brighton manager Roberto De Zerbi is known for his tactical innovation in transitional play, and his name has
cropped up a number of times when big clubs have an opening.
</item 34>

<item 35>
Paul Mitchell signed Tottenham and Chelsea superstars, fell out with Daniel Levy and has tailor-made plan for Manchester United (TalkSport,
2023-10-16T21:00:00+00:00)
"We are a long time from the Sir Alex Ferguson era. Erik ten Hag is a top coach from Ajax but they need a top blueprint not only for now but for the next five
years, and work towards that, and sometimes on that journey there are hard moments when you don't get the right results, even though you're doing the right
things.

"You have to know that, over that period, the consistency of the decision-making will yield a good end result. I think we've seen that both Manchester City and
Liverpool, that when you adopt that long-term strategy you can get real consistency and sustainable success.

"I think that's the biggest thing for Manchester United; putting down their identity of what they want to be today, but most crucially what they want to be in
five years' time, and where they want to be, and what they want to look like; from everything from young players, to the style of play, to the whole culture
peace in Manchester United."
</item 35>

<item 36>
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
</item 36>

<item 37>
Champions League permutations, scenarios: What teams need to qualify from groups for 2023/24 Round of 16 stage (Sporting News, 2023-12-12T21:28:00+00:00)
Paris Saint-Germain join them in the knockouts after a 1-1 draw between the teams at Signal Iduna Park — a result that also confirmed Dortmund as group winners.

Newcastle were briefly in second spot during the final matchday before letting their lead slip to AC Milan, who snatched the Europa League spot in the process.

The Rossoneri finished level on points with PSG but behind them based on their head-to-head tiebreaker.

Results

Date Fixture/Result Sept. 19 Milan 0-0 Newcastle Sept. 19 PSG 2-0 Dortmund Oct. 4 Dortmund 0-0 Milan Oct. 4 Newcastle 4-1 PSG Oct. 25 PSG 3-0 Milan Oct. 25
Newcastle 0-1 Dortmund Nov. 7 Dortmund 2-0 Newcastle Nov. 7 Milan 2-1 PSG Nov. 28 PSG 1-1 Newcastle Nov. 28 Milan 1-3 Dortmund Dec.
</item 37>

<item 38>
From Ten Hag’s future to a leaking roof: Ratcliffe’s Manchester United in-tray (The Guardian, 2023-12-25T10:00:20+00:00)
The manager’s future

Erik ten Hag’s team are treading water at precisely the wrong moment: as Sir Jim Ratcliffe takes charge of Manchester United’s sporting department before making
sweeping changes in the posts that will directly affect the manager. Richard Arnold has left despite officially staying until the end of the year and into his
role may come Jean-Claude Blanc, the CEO of Ratcliffe’s Ineos Sport, as the man Ten Hag reports to. Ten Hag’s line manager may change too, as Ratcliffe
considers whether a new football director is required, a position held by John Murtough. Ten Hag may have a first clue of his status in Ratcliffe’s new empire
if he is sounded out for his view of a prime factor in his ability to coach and manage the side to success: United’s transfer policy. This leads us to Murtough
…

Will Murtough survive?

The football director has no plans to depart but whether he remains in situ may be a matter for Ratcliffe.
</item 38>

<item 39>
From Ten Hag’s future to a leaking roof: Ratcliffe’s Manchester United in-tray (The Guardian, 2023-12-25T10:00:20+00:00)
No family member has given a press conference or interview during their 18-year tenure. Ratcliffe has arrived on a ticket of, partly, being the local lad made
good (Failsworth, where he was born, is next to Newton Heath, United’s birthplace) so if he proves as silent as the Americans then this will be: a) poor PR; and
b) just plain poor. Football fans can be classed as the most loyal citizens of any society but even the faith of United enthusiasts has been stretched by the
cold relationship created by the Glazers’ stance regarding communication. A tap-in, then, for Ratcliffe is to remedy this by opening and maintaining a regular
line into supporters.

The Glazer family have little relationship with the Manchester United fans – something Ratcliffe would do well to avoid.
</item 39>

<item 40>
European roundup: Bellingham helps Real Madrid go top while Bayern draw (The Guardian, 2023-09-30T21:17:47+00:00)
We showed character.” Bayern travel to Copenhagen in the Champions League next week.

Leipzig struck twice in six minutes with Loïs Openda putting them in front in the 20th when he completed a quick break. They scored again with Castello Lukeba
stabbing in after the goalkeeper Sven Ulreich misjudged a corner.

Bayern earned a 57th-minute penalty against the run of play for a handball and Kane cut the deficit with his eighth league goal. Only Manchester City’s Erling
Haaland, when he played for Borussia Dortmund, scored more often in his first six Bundesliga games with nine goals.

The Bavarians’ comeback was complete in the 70th with Kane clearing the ball in his own half and Musiala finding Sané for the equaliser.

Bellingham celebrates scoring Real Madrid’s third goal during their 3-0 away league win over Girona.
</item 40>

<item 41>
Champions League permutations, scenarios: What teams need to qualify from groups for 2023/24 Round of 16 stage (Sporting News, 2023-12-12T21:28:00+00:00)
29 Galatasaray 3-3 Manchester United Nov. 29 Bayern Munich 0-0 FC Copenhagen Dec. 12 FC Copenhagen 1-0 Galatasaray Dec. 12 Manchester United 0-1 Bayern Munich

Group B

Team GP W D L GD P Arsenal (Q) 6 4 1 1 +12 13 PSV (Q) 6 2 3 1 -2 9 Lens 6 2 2 2 -5 8 Sevilla 6 0 2 4 -5 2

Arsenal finished top of the pile and their 6-0 thrashing of Lens on matchday five confirmed them as winners of Group B.

PSV's comeback win over Sevilla meant have also qualified thanks to Lens' defeat. The Ligue 1 side beat their LaLiga opponents 2-1 to make sure of a Europa
League berth as PSV and Arsenal played out an entertaining 1-1 draw.
</item 41>

<item 42>
From Ten Hag’s future to a leaking roof: Ratcliffe’s Manchester United in-tray (The Guardian, 2023-12-25T10:00:20+00:00)
skip past newsletter promotion Sign up to Football Daily Free daily newsletter Kick off your evenings with the Guardian's take on the world of football Privacy
Notice: Newsletters may contain info about charities, online ads, and content funded by outside parties. For more information see our Newsletters may contain
info about charities, online ads, and content funded by outside parties. For more information see our Privacy Policy . We use Google reCaptcha to protect our
website and the Google Privacy Policy and Terms of Service apply. after newsletter promotion

Manchester United’s century old stadium needs an upgrade. Photograph: Greig Cowie/Shutterstock

Communications

The Glazers treat a microphone or TV camera as United fans do Liverpool or Manchester City: as a fierce enemy. No family member has given a press conference or
interview during their 18-year tenure.
</item 42>

<item 43>
Manchester United out of Europe after defeat to Bayern Munich (The Independent - Sports, 2023-12-12T22:38:05+00:00)
Sign up to Miguel Delaney’s Reading the Game newsletter sent straight to your inbox for free Sign up to Miguel’s Delaney’s free weekly newsletter Please enter a
valid email address Please enter a valid email address SIGN UP I would like to be emailed about offers, events and updates from The Independent. Read our
privacy notice Thanks for signing up to the

Football email {{ #verifyErrors }} {{ message }} {{ /verifyErrors }} {{ ^verifyErrors }} Something went wrong. Please try again later {{ /verifyErrors }}

Another infamous European night at Old Trafford. It should be a landmark low, but almost the most deflating element of this 1-0 defeat to Bayern Munich was how
grimly routine it all felt.

Manchester United, one of the grandest and richest names in this competition, have again gone out of the Champions League at the group stage. It is the third
time it has happened since Sir Alex Ferguson, meaning it’s their most common round of exit in that period.
</item 43>

<item 44>
European football: Eintracht Frankfurt hit Bayern for five in famous thrashing (The Guardian, 2023-12-09T20:46:25+00:00)
It started badly for the hosts with Mats Hummels sent off for a last-man foul at the edge of the box in the 15th minute, then a Ramy Bensebaini own goal put the
visitors in front just after the half-hour.

Dortmund equalised with the last kick of the first half when Niklas Suele volleyed in from the far post. But it was only a matter of time until Leipzig scored
again and they did it with Christoph Baumgartner in the 54th.

With Dortmund taking risks in search of an equaliser, Leipzig launched a counterattack and Yussuf Poulsen rifled in before Niclas Füllkrug scored deep in
stoppage time for some last-gasp drama. Leipzig are fourth on 29 points and now have a four-point lead over Dortmund in fifth place.
</item 44>

<item 45>
Liverpool vs Everton begins epic Saturday with World Cup semi-final as well as Chelsea vs Arsenal – and it could end with a bang (TalkSport,
2023-10-20T21:34:28+00:00)
They sit tenth in the table having won four and lost as many from their opening eight games.

But their most recent Premier League victory over Brentford may give the Red Devils hope their season is on the up.

Sheffield United vs Manchester United is live on talkSPORT - kick off is at 8:00pm

9 United got a dramatic win over Brentford before the international break Credit: Getty

An England vs South Africa double header

If you've had your football fix for the day, there's also a packed Saturday of rugby and cricket.

It's crunch time for England in the World Cups as they face South Africa in the semi-final of the Rugby World Cup and in the ODI Cricket World Cup.

After England secured victory over Fiji in the quarter-finals, they now look to overcome defending champions South Africa to advance into their second
consecutive Rugby World Cup final.
</item 45>

<item 46>
Another cruel comeback sees Newcastle perish in group of death (The Independent - Sports, 2023-12-13T22:16:07+00:00)
Sign up to Miguel Delaney’s Reading the Game newsletter sent straight to your inbox for free Sign up to Miguel’s Delaney’s free weekly newsletter Please enter a
valid email address Please enter a valid email address SIGN UP I would like to be emailed about offers, events and updates from The Independent. Read our
privacy notice Thanks for signing up to the

Football email {{ #verifyErrors }} {{ message }} {{ /verifyErrors }} {{ ^verifyErrors }} Something went wrong. Please try again later {{ /verifyErrors }}

It was the sequel Newcastle United did not want, the second cruel comeback in as many Champions League games. For some 45 minutes, including half-time, they
could savour the sight of a table that showed them in second, permitting them to imagine a date with Real Madrid or Bayern Munich in the knockout stages. And
then, little more than half an hour, they were ejected from Europe altogether.

Christian Pulisic’s equaliser threatened to condemn them to the Europa League.
</item 46>

<item 47>
Another cruel comeback sees Newcastle perish in group of death (The Independent - Sports, 2023-12-13T22:16:07+00:00)
Christian Pulisic’s equaliser threatened to condemn them to the Europa League. Samuel Chukwueze’s winner instead meant that spot goes to AC Milan. The group of
death went down to the dying minutes, but Newcastle have perished. They had savoured a return to Europe but there will be no continental trips for them in the
spring of 2024.

And, after Kylian Mbappe’s controversial 98th-minute leveller in Paris, they can rue the loss of another lead. Once again, they may feel entitled to believe
they should have won, but for different reasons. For much of the night, they were rampant and had Milan reeling. Yet, last season’s Champions League
semi-finalists hung in the game, scored twice and hit the woodwork twice more. For Newcastle, a third consecutive defeat may come with the sense that their
injuries came at a cost.
</item 47>

<item 48>
Paul Mitchell signed Tottenham and Chelsea superstars, fell out with Daniel Levy and has tailor-made plan for Manchester United (TalkSport,
2023-10-16T21:00:00+00:00)
Only leaving the side to reach the pinnacle of his job, finally stepping up from a head of recruitment to become sporting director at Monaco, Mitchell showed
just how big picture he is with an interview in 2021.

“I want to continue to drive standards in each and every department,” he said. “Psychology, sports science, nutrition, medicine, the way we travel, the way we
refuel.

“Everything, every element I think we need to keep pushing to its maximum to try and be the best we possibly can.”

Having worked in football management for over a decade, Mitchell’s career has always been about the long term for his club’s, with the young signings he’s made
often only paying off after he’s left.

One in particular was 2022/23 Premier League top scorer Son, who perfectly sums up his philosophy.

“I took quite a lot of criticism in my first year at Tottenham for some of the decisions and Sonny was kind of at the centre of that,” he explained.
</item 48>

<item 49>
Manchester divided as ten Hag pressure mounts after United Hammered, Ange-ball pays off again as Spurs sink Everton (The Roar | Sports Writers Blog,
2023-12-23T21:19:19+00:00)
Klopp said Tsimikas’ collarbone was “definitely broken”, adding he will be “out for a long time.”

Andros Townsend headed the winner for Luton Town as they beat Newcastle United in their first match since captain Tom Lockyer suffered a cardiac arrest agasint
Bournemouth a week earlier.

Advertisement

PURE ANGE-BALL! Richarlison scores against his old club to give Tottenham the lead! ????



"What a superb goal from Spurs – they just passed their way through Everton!" ????



Stream #PLGoalRush LIVE, or on-demand after, here ????
</item 49>

<item 50>
Leaky defence ‘isn’t good enough’ and ‘scars’ grow from throwing away leads – It’s all going wrong for Manchester United in Europe (TalkSport,
2023-11-29T23:40:49+00:00)
4 Fernandes criticised their lack of ability to kill games off Credit: Getty

He added: "It's too bad to be honest, I don't want to be too negative but for what we've been doing in the Champions League is not enough, we have to control
our games every time.

"It's not the first game we've had like this, even with FC Copenhagen, I understand we had one player less but we scored to make it 3-2 and we had to secure the
result.

"We have to understand in these kind of games, in these kind of stages, you have to be smart enough and manage the game better."

United have also conceded 14 goals in the Champions League group stages, a new and unwanted record for the club that could get worse when they face Bayern in
the final match.
</item 50>

<item 51>
Champions League permutations, scenarios: What teams need to qualify from groups for 2023/24 Round of 16 stage (Sporting News, 2023-12-12T21:28:00+00:00)
3 Inter Milan 1-0 Benfica Oct. 24 Inter Milan 2-1 RB Salzburg Oct. 24 Benfica 0-1 Real Sociedad Nov. 8 Real Sociedad 3-1 Benfica Nov. 8 RB Salzburg 0-1 Inter
Milan Nov. 29 Benfica 3-3 Inter Milan Nov. 29 Real Sociedad 0-0 RB Salzburg Dec. 12 RB Salzburg 1-3 Benfica Dec. 12 Inter Milan 0-0 Real Sociedad

Group E

Team GP W D L GD P 1. Atletico (Q) 6 4 2 0 +11 14 2. Lazio (Q) 6 3 1 2 0 10 3. Feyenoord 6 2 0 4 -1 6 4.
</item 51>

<item 52>
Ten Hag’s Manchester United stand up and die at club stuck in the past tense | Barney Ronay (The Guardian, 2023-12-12T23:53:03+00:00)
Finally you get to manage the everyday metrics on which you will be judged; team, results, style, energy, messaging. Win things, improve players, create a
coherent and happy internal culture: but do it during an unceasing takeover circus while star players sulk and brief against you, while the ghost of Hamlet’s
father still skulks in the eaves. This felt like the end of one thing, perhaps even the beginning of the end of something else.
</item 52>

<item 53>
Man United next manager: Assessing candidates to replace Erik ten Hag if Red Devils sack Dutch boss (Sporting News, 2023-12-13T20:52:15+00:00)
As Manchester United's season continues to slip away, the pressure around Dutch boss Erik ten Hag continues to get more palpable.

The latest slip saw the Red Devils crash out of Europe as they fell 1-0 to Bayern Munich on the final day of Champions League group-stage play, finishing bottom
of their four-team group to leave them eliminated from Europe in their worst performance in the competition since 2005.

On top of that, they set the record for most goals against in a Champions League group stage by an English club, with 15 conceded in their six games. Their
defensive record has collapsed as the season goes on: from a Premier League standpoint, they sit eighth in the English top flight, but their -5 goal
differential is the worst of any club in the top 10.

With Jim Ratcliffe having now completed the formalities around his investment into the club, taking control of 25% of his boyhood club after a year of
negotiations, the pressure will be piled on even more.
</item 53>

<item 54>
Erik ten Hag could pay the price for Manchester United’s incompetent Champions League campaign (The Independent - Sports, 2023-12-12T22:36:20+00:00)
Which, as the German champions have not lost in 40 group-stage games in this competition and United have not beaten anyone resembling a top team this season,
always felt unlikely.

This was far from their worst performance of the season, nowhere near as bad as Bournemouth or Crystal Palace or Newcastle, or the other defeat to Newcastle.
They were not as self-destructive as they had been in Denmark and Turkey and at home to Galatasaray. But they still lost.

Harry Maguire’s injury forced him off the pitch as 36-year-old Jonny Evans replaced him (EPA)

And they still went out, with four points, in fourth place. Go back a couple of months and Raphael Varane had said United could win the Champions League. On a
night when Ten Hag seemed to revise his opinion of the quadruple Champions League winner, the defender may need a rethink. Instead, United won a lone game in it
and even that required a penalty save to deny FC Copenhagen a draw.
</item 54>

<item 55>
European roundup: Bellingham helps Real Madrid go top while Bayern draw (The Guardian, 2023-09-30T21:17:47+00:00)
Bayern Munich struck twice in the second half to come from two goals down and snatch a 2-2 draw at RB Leipzig but the champions dropped to third in the
Bundesliga with their second draw of the season.

Goals from Leroy Sané and Harry Kane cancelled out Leipzig’s first-half lead but the result left Bayern on 14 points, two behind the leaders, Bayer Leverkusen.
Leipzig, who host Manchester City in the Champions League next week, are fifth, a further point behind.

“Two very different halves from our perspective,” the Bayern coach, Thomas Tuchel, said. “In the first we started well but only for the first two minutes and
missed that huge chance.

“We were too slow, made too many mistakes and were not courageous enough. After the break we showed a different mentality. It was a bit wild, with a lot of risk
but it is a positive result, not to lose after being 2-0 down. We showed character.” Bayern travel to Copenhagen in the Champions League next week.
</item 55>

<item 56>
Ten Hag’s Manchester United stand up and die at club stuck in the past tense | Barney Ronay (The Guardian, 2023-12-12T23:53:03+00:00)
They still have the FA Cup, and the extended pursuit of fourth or even fifth place, although the state of the coefficient means the thing that might keep
Manchester United out of Europe next season could be Manchester United being so bad in Europe this season. Maybe City can revive their fortunes by winning the
Champions League again.

Ten Hag will take the blame of course for the early exit and plenty of mistakes have been made, not least in the players the manager has been allowed to sign.
In reality assessing the job any United manager does with this team involves applying a series of filters. To be United manager is to undertake three concurrent
roles.

First you must manage the past, which is constantly in the room and which skews every act, achievement and expectation. Second you must manage the dysfunction
of the present, which expresses itself in every detail from a leaking stadium roof to the deep ills of a playing squad peopled with squatters and long‑term
missteps.
</item 56>

<item 57>
Salah seals emphatic Europa League win for Liverpool against Toulouse (The Guardian, 2023-10-26T21:00:42+00:00)
Aberdeen's hopes of navigating a route through the Conference League group stage suffered a major blow as they threw away a two-goal lead to lose 3-2 against
PAOK Salonika on a rollercoaster night at Pittodrie. Having weathered heavy pressure in a goalless first half, Barry Robson's men found themselves two goals to
the good by the hour mark thanks to Bojan Miovski and Dante Polvara. But a stunning comeback saw the Greek side take three points after goals from substitutes
Kiril Despodov and captain Vieirinha, and a stoppage-time penalty, awarded after a VAR check, from Stefan Schwab. Was this helpful? Thank you for your feedback.

It was soon three when Gravenberch surged through the Toulouse midfield and found Jones. The midfielder’s shot was blocked by Mikkel Desler but rebounded off
Jones into the path of Núñez, who lashed a thumping finish into the roof of Restes’ net.

The second half was memorable mainly for misses.
</item 57>

<item 58>
Liverpool vs Everton begins epic Saturday with World Cup semi-final as well as Chelsea vs Arsenal – and it could end with a bang (TalkSport,
2023-10-20T21:34:28+00:00)
And they boast a brilliant record against the Blues of late, winning six out of their last seven meetings.

They have triumphed in their last three trips to Stamford Bridge, and haven't lost in a London derby since May 2022.

As for Chelsea, they go into their match against the Gunners hopeful of a result having won their last three games in all competitions.

Both teams face injury doubts, with Arsenal to potentially be without Bukayo Saka and William Saliba, while it remains to be seen if Reece James and Armando
Broja feature for the hosts.

9 Saka missed Arsenal's 1-0 victory over City at the Emirates last time out Credit: Getty

Sheffield United desperate for points against lacklustre Manchester United

With just one point on the board, Sheffield United's season could not be going much worse given they are rock bottom.

With a fixture against Manchester United on the cards, though, they may feel their hopes could be looking up given Erik ten Hag's men disappointing season.
</item 58>

<item 59>
Ten Hag’s Manchester United stand up and die at club stuck in the past tense | Barney Ronay (The Guardian, 2023-12-12T23:53:03+00:00)
After all that pressure, all that tender hope, it looked a bit like a training goal.

skip past newsletter promotion Sign up to Football Daily Free daily newsletter Kick off your evenings with the Guardian's take on the world of football Privacy
Notice: Newsletters may contain info about charities, online ads, and content funded by outside parties. For more information see our Newsletters may contain
info about charities, online ads, and content funded by outside parties. For more information see our Privacy Policy . We use Google reCaptcha to protect our
website and the Google Privacy Policy and Terms of Service apply. after newsletter promotion

And that was pretty much that. From here United’s season continues to narrow. They can’t win the league now, can’t win the Champions League, can’t win the
Carabao Cup.
</item 59>

<item 60>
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
</item 60>

<item 61>
Chelsea secure last-eight spot after Raheem Sterling sinks Blackburn (The Guardian, 2023-11-01T22:03:18+00:00)
“But we need to be careful and little by little he will get back to full fitness.”

Blackburn’s fortunes since Andy Cole scored the winning goal that saw off Tottenham in the final of this competition more than 20 years ago under Graeme Souness
have seen the Lancashire club drop down to the third tier for a season before coming close to reaching the Championship playoffs in the past two campaigns.

They currently find themselves 12th after an inconsistent start but Tomasson opted against sending out his first-choice team despite Chelsea’s recent
vulnerabilities at home, with the 26-year-old captain Lewis Travis the oldest player he selected.

Benoît Badiashile opens the scoring for Chelsea from close range in the first half. Photograph: Javier García/Shutterstock

“It was the millionaires of the Premier League against the youngsters of the Championship,” reflected the former Denmark forward. “We should be proud of this
performance.”
</item 61>

<item 62>
European roundup: Bellingham helps Real Madrid go top while Bayern draw (The Guardian, 2023-09-30T21:17:47+00:00)
Photograph: David S.Bustamante/Soccrates Images/Getty Images

In Spain Real Madrid outclassed Girona 3-0 to return to the top of LaLiga, thanks to goals from Joselu, Aurélien Tchouaméni and Jude Bellingham.

Real moved on to 21 points from eight games, one ahead of Barcelona, who beat Sevilla 1-0 at home on Friday. Girona dropped to third.

“I feel very good. I have freedom of movement and I’m enjoying football. Whenever I put on this shirt I always try to do my best,” said Bellingham.

Real will also be buoyed up by the performance of Vinícius Jr, who looked lively in his first start since returning from a thigh muscle injury, before being
taken off in the 68th minute. Real’s coach, Carlo Ancelotti, said: “It was a solid, convincing game.
</item 62>

<item 63>
Inside the Man United takeover and it’s anything but smooth sailing for Sir Jim Ratcliffe as he seeks board vote (TalkSport, 2023-10-18T21:30:00+00:00)
As and when it does get as far as a vote, Ratcliffe can be confident it will be ratified seeing as half of the 12-strong board are members of the Glazer family
and in the event of a split vote, Joel and Avram as co-chairmen will have the deciding say.

Even once the final deal is agreed, it is likely to take at least a couple of months for Ratcliffe to pass the Premier League’s owners and directors test, which
has been made more stringent since Portsmouth became the first top-flight side to go into administration in 2010.

5 Ratcliffe, one of Britain's wealthiest men, previously tried to buy Chelsea

WHAT DOES THE FUTURE LOOK LIKE UNDER RATCLIFFE’S INEOS GROUP?

Ratcliffe is demanding an executive role and overall control of day-to-day football matters and plans to appoint his own sporting director, with former
Tottenham and Southampton transfer guru Paul Mitchell one of the main names in the frame.
</item 63>

<item 64>
Inside the Man United takeover and it’s anything but smooth sailing for Sir Jim Ratcliffe as he seeks board vote (TalkSport, 2023-10-18T21:30:00+00:00)
TIMELINE OF THE TAKEOVER SAGA

It was in November 2022 as Qatar became the centre of the football universe during the controversial 2022 World Cup that the Glazers revealed they were looking
to cash in all or at least some of their shares.

The bombshell announcement was seen by the majority of Manchester United fans as the beginning of the end of the divisive and destructive regime that began with
a now-outlawed leveraged buyout in 2005 and saddled the club with debts that at one stage soared to as high as £1bn.

Brothers Joel and Avram, the two most hands-on of the six Glazer siblings who have overall control of United, had instructed the New York-based Raine banking
group to handle the bidding process.
</item 64>

<item 65>
From Ten Hag’s future to a leaking roof: Ratcliffe’s Manchester United in-tray (The Guardian, 2023-12-25T10:00:20+00:00)
Old Trafford (and the training ground)

To find an apt shorthand for the lurching ship that is United, end the search at the roof of their stadium where on Manchester’s (many) wet days rain leaks
through. Old Trafford remains a storied venue but as it continues to crumble the tale of disrepair has become a central narrative in its recent history. As
Premier League titles have become scarce (zero in a decade) the tale of neglect of a ground that dates to 1910 is emblematic of the Glazers’ quasi‑absentee
proprietorship. Ratcliffe will invest $300m (£237m) into infrastructure but this is small beer when considering the multibillion-pound facelift or new venue
required. There is also the cramped Carrington base: as on Sir Matt Busby Way, the footprint is large at the training ground but the configuration and
facilities are ageing – badly.
</item 65>

<item 66>
Manchester United face Galatasaray with high hopes but bad memories (The Guardian, 2023-11-27T22:30:42+00:00)
The match on Wednesday is not a knockout game but in truth the scenario is not much different. Defeat against Galatasaray would again end United’s Champions
League’s campaign prematurely while a win, assuming Copenhagen lose against Bayern Munich, would put qualifying for the latter stages back in their hands.
United will face the same atmosphere as they did 30 years ago because the home fans know victory would turn their subsequent trip to Denmark into a potential
shootout for who goes through with Bayern, with the achievement of knocking out a club with the storied history of United only adding to the pleasure.

In 1993 everyone was on a learning curve at United. It was their first return to Europe’s top table after an absence of 24 years. Much of the squad had won the
European Cup Winners’ Cup in 1990‑91 but this was a clear step up.
</item 66>

<item 67>
Ten Hag’s Manchester United stand up and die at club stuck in the past tense | Barney Ronay (The Guardian, 2023-12-12T23:53:03+00:00)
Photograph: Adam Vaughan/EPA

They held the ball nicely, probed in neat, clipped, mannered attacks. A lot seemed to hinge on how desperately Bayern felt the need to twist that scalpel,
whether they could really be bothered to take this thing to the wall. United defended well. Their waves of pressing drew waves of applause. Everyone here seemed
to be trying.

But with 58 minutes gone Copenhagen scored and United’s hopes began to slip beneath the waves. Just over 10 minutes later Bayern made it 1-0 in Manchester.
Kingsley Coman got it, granted a huge expanse of time and space in front of the United goal, enough to set himself, as though taking a penalty, and belt the
ball into the corner. The moment was made by a delightfully sneaky round‑the‑corner pass from Kane. After all that pressure, all that tender hope, it looked a
bit like a training goal.
</item 67>

<item 68>
Inside the Man United takeover and it’s anything but smooth sailing for Sir Jim Ratcliffe as he seeks board vote (TalkSport, 2023-10-18T21:30:00+00:00)
That raises doubts over the future of current sporting director John Murtough and chief executive Richard Arnold, although manager Erik ten Hag is believed to
be on a solid footing despite United’s poor start to the season.

Expect Sir Dave Brailsford, the mastermind behind Team GB’s cycling success at the London 2012 Olympics and director of sport for Ratcliffe’s company INEOS, to
have a prominent role in any reshuffle.

Ratcliffe also has ambitious plans to upgrade Old Trafford and turn it into a 90,000-seat stadium.

He wants the deal ratified in time for the January transfer window, however due to FFP concerns, there is no guarantees United will be able to spend big.

Despite the fact he turns 71 a day before the board meeting, it appears Ratcliffe’s plans centre around long-term stability and success rather than a short-term
turnaround in United’s fortunes.
</item 68>

<item 69>
Champions League permutations, scenarios: What teams need to qualify from groups for 2023/24 Round of 16 stage (Sporting News, 2023-12-12T21:28:00+00:00)
Feyenoord 6 2 0 4 -1 6 4. Celtic 6 1 1 4 -10 4

Atletico Madrid and Lazio confirmed themselves as the two qualifiers for the Round of 16 before the final matchday. Top spot in Group E was decided by their
showdown in the Spanish capital on December 13, with Atleti winning 2-0. Feyenoord finish third and drop into the Europa League.

Results

Date Fixture/Result Sept. 19 Feyenoord 2-0 Celtic Sept. 19 Lazio 1-1 Atletico Oct. 4 Atletico 3-2 Feyenoord Oct. 4 Celtic 1-2 Lazio Oct. 25 Feyenoord 3-1 Lazio
Oct. 25 Celtic 2-2 Atletico Nov. 7 Atletico 6-0 Celtic Nov.
</item 69>

<item 70>
Erik ten Hag could pay the price for Manchester United’s incompetent Champions League campaign (The Independent - Sports, 2023-12-12T22:36:20+00:00)
There was not even the sense of heroic failure that accompanied their quarter-final exit to Bayern in 2010. There was just crushing failure. Because it wasn’t
Bayern who eliminated them. It was Galatasaray, who won at Old Trafford and scored six goals over 180 minutes against United. It was FC Copenhagen, who
qualified instead of them. Rasmus Hojlund’s former club will be in the last 16. His current one won’t. Copenhagen will be the anomalies in the draw, the
outsiders with the spot that had seemed reserved for United.

Manchester United’s defeat means they miss out on a spot in the Europa League (PA)

Instead, they are cast out of continental competition altogether. Europe’s sinking superpower have become just the fourth English team to prop up a Champions
League group when it concluded. There was something predictable about the manner of their demise; their defence was unlocked by Harry Kane, with a lovely flick.
</item 70>

<item 71>
Chelsea secure last-eight spot after Raheem Sterling sinks Blackburn (The Guardian, 2023-11-01T22:03:18+00:00)
There will be a team from the English Football League in the semi-finals with League One Port Vale hosting Championship Middlesbrough. PA Media

Draw Everton v Fulham; Chelsea v Newcastle; Port Vale v Middlesbrough; Liverpool v West Ham. Ties to be played week commencing 18 December. Was this helpful?
Thank you for your feedback.

Reece James was also a constant menace to Blackburn’s defence as he started for the first time since the opening day of the season on his return from injury and
Pochettino admitted he is delighted to have his captain back.

“He is one of the best full-backs in the world and to have been without him for so long has been difficult,” he said. “But we need to be careful and little by
little he will get back to full fitness.”
</item 71>

<item 72>
Chelsea secure last-eight spot after Raheem Sterling sinks Blackburn (The Guardian, 2023-11-01T22:03:18+00:00)
Having played his part in Badiashile’s opening goal in the defender’s first appearance of the season with a cheeky nutmeg to combine with Conor Gallagher from a
quickly-taken corner, Palmer was also involved in Sterling’s goal that sealed this victory in the second half.

Quick Guide Carabao Cup quarter-final draw Show Newcastle will travel to Chelsea in the quarter-finals of the Carabao Cup after knocking out both Manchester
clubs. Eddie Howe's side followed up their victory over City with a 3-0 win over United at Old Trafford with goals from Miguel Almirón, Lewis Hall and Joe
Willock. The Magpies will now face five-times winners Chelsea, who beat Championship Blackburn thanks to goals from Benoît Badiashile and Raheem Sterling at
Stamford Bridge. West Ham's reward for a 3-1 victory over Arsenal is a trip to Anfield to take on Liverpool, who edged out Bournemouth 2-1 thanks to Darwin
Núñez's superb winner, while Everton will play Fulham.
</item 72>

<item 73>
Inside the Man United takeover and it’s anything but smooth sailing for Sir Jim Ratcliffe as he seeks board vote (TalkSport, 2023-10-18T21:30:00+00:00)
In November, it will have been a year since the deeply unpopular Glazer family left Manchester United fans rejoicing by announcing they were open to offers for
England’s most iconic football club.

Eleven months on and the saga that, at times has resembled an X-Factor style judges houses audition, may finally be coming to an end as British petrochemicals
billionaire Sir Jim Ratcliffe closes in on a partial takeover.

5 Sir Jim Ratcliffe has an offer on the table for 25 per cent stake of Manchester United Credit: AFP

Ratcliffe’s £1.3billion offer for a 25 per stake in the club he has supported since childhood will be high on the agenda when United’s board of directors meet
on Thursday, but how did we get to this point, what happens next and what could the future look like at Old Trafford?
</item 73>

<item 74>
Ten Hag’s Manchester United stand up and die at club stuck in the past tense | Barney Ronay (The Guardian, 2023-12-12T23:53:03+00:00)
We remember Onana also diving out of the way of the ball in Istanbul. Casemiro’s red card, lost leads in Manchester, Marcus Rashford unfairly convicted of a
venomous stamp in Copenhagen, when frankly, he’s just not that kind of semi-interested footballer.

And yet with both group games blank at half-time United were still just one goal away here from going through to the last 16, which really would have made for
an excellent punchline. It wasn’t to be. For all their own flaws Bayern are basically a good version of whatever it is United are attempting to piece together.
Kimmich‑Goretzka‑Musiala is an A grade version of Amrabat‑McTominay‑Fernandes. Manuel Neuer is the thing Onana is trying so earnestly to be. Bayern actually did
go ahead and sign Harry Kane.

Harry Kane (centre) and his Bayern Munich teammates applaud fans after their Champions League victory at Old Trafford.
</item 74>

<item 75>
Champions League permutations, scenarios: What teams need to qualify from groups for 2023/24 Round of 16 stage (Sporting News, 2023-12-12T21:28:00+00:00)
7 Atletico 6-0 Celtic Nov. 7 Lazio 1-0 Feyenoord Nov. 28 Lazio 2-0 Celtic Nov. 28 Feyenoord 1-3 Atletico Dec. 13 Atletico 2-0 Lazio Dec. 13 Celtic 2-1 Feyenoord

Group F

Team GP W D L GD P 1. Bor. Dortmund (Q) 6 3 2 1 +3 11 2. PSG (Q) 6 2 2 2 +1 8 3. AC Milan 6 2 2 2 -3 8 4. Newcastle 6 1 2 3 -1 5

Group F confirmed one qualifier ahead of the final round of matches with the impressive Borussia Dortmund sealing their place in the Round of 16.
</item 75>

<item 76>
Ten Hag demands both positivity and pragmatism from erratic Onana (The Guardian, 2023-10-28T21:30:25+00:00)
after newsletter promotion

This is what Ten Hag has overseen in recent weeks as the protracted sale of the club has entered a new phase, with Sir Jim Ratcliffe’s bid to buy 25% for an
inflated £1.3bn in return for control of football policy expected to go through imminently. But despite any implications this may have for the futures of Ten
Hag’s players, the manager himself does not think the matter is a distraction.

Bruno Fernandes volleys home for Manchester United against Burnley – one of two goals he has scored for the club this season. Photograph: Matthew
Peters/Manchester United/Getty Images

“Of course, they are committed to the club but especially they are committed to this team,” Ten Hag says. “They want to be successful and are therefore aware
you need [to focus on] the team, your teammates. That is how the players are thinking and they are not thinking about strategic reviews or structures or
whatever.”

On Sunday at 3.30pm we will find out just how focused United’s players are.
</item 76>

<item 77>
Manchester United out of Europe after defeat to Bayern Munich (The Independent - Sports, 2023-12-12T22:38:05+00:00)
The performance this season was so bad that they find themselves out of Europe altogether as the bottom team in the group, although some at the club might find
solace from that. There wasn’t much else. The second place they aimed for has instead gone to Copenhagen, a club with a fraction of United’s budget. That is
where the damage was done.

While that meant there was only ever a slim hope of going through – and the Danish side’s victory over Galatasaray ensured any win would be irrelevant – the
club’s rich legacy in this competition was built on such defiance. There was absolutely none of it here.

There was nothing much at all. Where was the energy? Where was the intensity? The Stretford End eventually implored United to “attack attack attack” but the
complete absence of any such impulses eventually left some of the stadium booing the side off at the end.
</item 77>

<item 78>
City old boy has final say for Chelsea in eight-goal thriller, supreme Salah leads Liverpool surge (The Roar | Sports Writers Blog, 2023-11-12T20:48:50+00:00)
Stream #PLGoalRush LIVE ???? https://t.co/BkLCmmvfda#OptusSport #PL pic.twitter.com/2wvzl1wjrG — Optus Sport (@OptusSport) November 12, 2023

Only Haaland – 13 – has scored more in the Premier League this season than the Egypt international, who took his tally to 10 by scoring for the sixth successive
home game to write another entry in club’s history books.

Advertisement

Diogo Jota’s late strike then put a quick end to questions over Liverpool’s mini-stumble after the draw at Luton and Europa League defeat in Toulouse.

Aston Villa moved to fifth, three points off the top, with their 3-1 win over Fulham at Villa Park, courtsey of an own goal from Antonee Robinson before strikes
from John McGinn and Ollie Watkins.
</item 78>

<item 79>
Liverpool vs Everton begins epic Saturday with World Cup semi-final as well as Chelsea vs Arsenal – and it could end with a bang (TalkSport,
2023-10-20T21:34:28+00:00)
And Klopp has a new worry: the Reds are without Andy Robertson after the left-back suffered a shoulder injury while on international duty with Scotland.

His absence could open up a gap in their defence for Everton to exploit.

The Toffees were winless in their first five games, but have since picked up two much-needed wins.

But Everton are up against the odds, having won just one out of the last 25 previous Merseyside derbies.

Liverpool vs Everton is live on talkSPORT at 12:30pm on October 21

9 Sean Dyche's side go into the Merseyside derby as heavy underdogs Credit: Getty

Crystal Palace look to end Newcastle's building momentum

The Magpies have been on an impressive run of form across all competitions, knocking last year's treble winners Manchester City out the Carabao Cup while
defeating Paris Saint-Germain 4-1 in the Champions League.

But Crystal Palace proved to be an unbeatable obstacle for Newcastle last season.
</item 79>

<item 80>
Manchester United out of Europe after defeat to Bayern Munich (The Independent - Sports, 2023-12-12T22:38:05+00:00)
This is the current reality for United. They obviously have many more issues than the goalkeeper – as illustrated by the goal itself – but a strange season for
Ten Hag’s primary signing only continues. United’s problems meanwhile combined. There were so many errors leading to the goal, to go with all of those that have
characterised this entire European campaign.

That can now be talked about definitively, since it has been decisively ended. It is a low but just part of a decade of disappointment in the competition that
has seen this club rise to its most emotional heights.

This game never threatened to do that. United never threatened at all. They’d been involved in so many ludicrously chaotic matches that the biggest of all ended
up being a non-event.
</item 80>

<item 81>
Manchester United face Galatasaray with high hopes but bad memories (The Guardian, 2023-11-27T22:30:42+00:00)
In 2020‑21, they lost their final two group games and were eliminated, while back in 2015-16, Wolfsburg won the deciding group match to knock out United.

Mauro Icardi celebrates scoring the winner for Galatasaray in their 3-2 win at Old Trafford in early October. Photograph: Darren Staples/AFP/Getty Images

When it comes to pressure in the Champions League of late, United do not cope well and there are few events trickier than a night in Istanbul. Pallister smiled
at a bell boy at the team hotel and got a finger across the throat in response, Brian McClair had a cleaner bang on his bedroom ceiling in the night and other
players received numerous phone calls to disrupt their sleep. The current squad could face the same level of malevolence and need to be prepared.

United have done little learning in recent times, repeating the same failures in Europe’s elite competition.
</item 81>

<item 82>
European football: Eintracht Frankfurt hit Bayern for five in famous thrashing (The Guardian, 2023-12-09T20:46:25+00:00)
Turn on sport notifications. Was this helpful? Thank you for your feedback.

“There is no need for an explanation,” said Bayern’s midfielder Thomas Müller. “We have to congratulate Frankfurt who deserved the win. They took the fight out
of us in that first half hour. When you lose 5-1 then a reaction has to follow. We won’t lose our heads now. We don’t have enough time but we will bounce back.”

Bayern, who have a game in hand after last week’s game against Union Berlin was postponed due to snow, remain in second place on 32 points, with the leaders,
Bayer Leverkusen, on 35, travelling to third-placed VfB Stuttgart, who have 30 points, on Sunday.

Later, RB Leipzig beat 10-man Borussia Dortmund 3-2 to tighten their grip on fourth place and put a further dent in their opponents’ title hopes.
</item 82>

<item 83>
Theatre producer and Everton chairman Kenwright dies (BBC News - Entertainment & Arts, 2023-10-24T16:32:09+00:00)
Chief executive Denise Barrett-Baxendale, chief finance and strategy officer Grant Ingles and non-executive director Graeme Sharp have all since left their
boardroom roles, but Kenwright remained in his post as chairman until his death.

In September, owner Moshiri agreed to sell his 94% stake to American investment fund 777 Partners.

The club said Kenwright had "worked hard" alongside Moshiri "right up until the day" of his liver operation to help facilitate the proposed takeover.

Moshiri said he was "deeply saddened" by the death of his "great friend".

"Bill was a force of nature and he certainly changed my life nearly 10 years ago when he first spoke to me about getting involved with the club he adored," said
Moshiri.

"He told me about this incredible club, a club that not only has history and heritage but was also a beating heart of our community and for that I will always
be grateful.

"He was a special soul, a man successful in so many different walks of life.
</item 83>

<item 84>
Manchester United face Galatasaray with high hopes but bad memories (The Guardian, 2023-11-27T22:30:42+00:00)
It is 30 years since Manchester United’s most famous trip to Istanbul with Champions League elimination on the line. Galatasaray created an unwelcome hell that
Cerberus would have been proud of and a night of sin ended with Alex Ferguson’s side being dumped out of Europe.

United, realistically, required a win to progress after drawing 3‑3 in the first leg of the second‑round tie at Old Trafford but the atmosphere in Turkey
subdued the visitors and the second leg stuttered to a goalless draw. Eric Cantona was sent off late on for his frustrations with the referee and the home
team’s addiction to timewasting. There was a post-match melee in the tunnel involving the United squad and riot police as the trip ended like it began – with
intimidation. Many of United’s team froze, unable to deal with the ferocious and vociferous atmosphere they faced.

The match on Wednesday is not a knockout game but in truth the scenario is not much different.
</item 84>

<item 85>
Inside the Man United takeover and it’s anything but smooth sailing for Sir Jim Ratcliffe as he seeks board vote (TalkSport, 2023-10-18T21:30:00+00:00)
5 Joel and Avram Glazer put the Red Devils up for sale in November 2022 Credit: AFP

5 United supporters are desperate to see the Glazers depart Old Trafford Credit: Twitter

The fact the Glazers will remain in situ has not gone down well with supporters, but this is seen as the first step to Ratcliffe eventually removing the
Americans and taking overall control.

The exact timescale as to when that happens remains vague and how much it will cost Ratcliffe overall could depend on United’s sporting and commercial success
in the coming seasons.

Thursday’s board meeting was pre-arranged and while it is expected that Ratcliffe’s proposal will discussed in detail, sources close to United have indicated to
talkSPORT that it is far from guaranteed it will be put to a vote with several details still to be thrashed out.
</item 85>

<item 86>
Inside the Man United takeover and it’s anything but smooth sailing for Sir Jim Ratcliffe as he seeks board vote (TalkSport, 2023-10-18T21:30:00+00:00)
This was a move mainly influenced by the fact Raine had managed to broker a deal with Todd Boehly to commit to invest £4.5bn to take control of Chelsea, giving
the Glazers grand ideas they could rake in as much as DOUBLE for a global sporting institution like United.

After several rounds of bidding, it quickly became clear the race for United was a straight shootout between Oldham-born Ratcliffe, who had previously offered
£4bn to buy Chelsea, and Qatari Sheikh Jassim bin Al Thani, who also professed to being a lifelong Red Devils fan and set up the ’92 Foundation’ in tribute to
the famous class of ’92 of David Beckham and company.
</item 86>

<item 87>
Ten Hag’s Manchester United stand up and die at club stuck in the past tense | Barney Ronay (The Guardian, 2023-12-12T23:53:03+00:00)
As the seconds ticked down at the end of a Champions League season‑ender that felt like a gentle, even quite tender, act of sporting euthanasia, the only noise
inside Old Trafford was the sound of the Bayern Munich fans singing an impressively sustained version of Football’s Coming Home. A little later they sang Is
This A Library? Actually, no, it’s more of a museum. They chanted “Auf Wiedersehen” at the departing members of the home support who, frankly, had done pretty
well to stick it out to that point.

The good news for Erik ten Hag at the end of this low-fi 1-0 defeat is that United’s players didn’t lie down and die at Old Trafford. Instead they stood up and
died, running hard and creating a kind of simulacrum of a functioning elite team.

This was not a group of players in revolt or drained of spirit. They looked like what they are, a muddled creation, stitched together out of parts and off-cuts.
</item 87>

<item 88>
Manchester divided as ten Hag pressure mounts after United Hammered, Ange-ball pays off again as Spurs sink Everton (The Roar | Sports Writers Blog,
2023-12-23T21:19:19+00:00)
Stream LIVE, or on-demand after, here ???? https://t.co/wdM7tdgfb9#OptusSport pic.twitter.com/n7dqm1qnUH — Optus Sport (@OptusSport) December 23, 2023

Advertisement

Arsenal led through defender Gabriel’s fourth-minute header from Martin Odegaard’s free kick on Saturday (local time), but Mohamed Salah beat David Raya at his
near post to level in the 29th.

Liverpool came closest in the second half and hit the woodwork twice, through Trent Alexander-Arnold and substitute Harvey Elliott.

Mikel Arteta’s team go into Christmas a point clear of Liverpool and third-placed Aston Villa.

Liverpool defender Kostas Tsimikas broke his collarbone when he collided with Jurgen Klopp on the sideline.

Tsimikas was challenged by Arsenal forward Bukayo Saka and stumbled into Klopp, who fell on top of him.
</item 88>

<item 89>
Man United next manager: Assessing candidates to replace Erik ten Hag if Red Devils sack Dutch boss (Sporting News, 2023-12-13T20:52:15+00:00)
However, it's also possible he decides to stay on for the 2026 World Cup cycle, particularly if England have a good tournament in Germany. In that instance, he
would only be available for double duty on a temporary basis, and that would simply be too messy to outweigh the benefits. Brazil are currently in that boat,
and it's all gone wrong for Fernando Diniz despite his Copa Libertadores victory with Fluminense.

Mauricio Pochettino

In the event Todd Boehly proves to sport just as itchy a trigger finger as his successor Roman Abramovich at Chelsea, it's possible that Mauricio Pochettino
becomes available should Manchester United look to move on from Erik ten Hag. But would he really be a sellable hire, having just failed in London after bombing
at PSG and departing Tottenham in acrimonious manner? It seems unlikely that United would be interested in someone who demands significant club control and will
have just been fired from a struggling league rival.
</item 89>

<item 90>
Ten Hag’s Manchester United stand up and die at club stuck in the past tense | Barney Ronay (The Guardian, 2023-12-12T23:53:03+00:00)
The 1990s were a hell of a decade. They still are around here.

'We've lost decisive players': Ten Hag says injuries were key to Champions League exit – video

So much for the good news then. The bad news is that Ten Hag’s United have now compiled arguably the worst performance by any English team in a Champions League
group stage. OK, it’s no Blackburn Rovers. But there are extra marks here for United’s pedigree, for the fact the group really wasn’t much of a group, and for
United managing to finish bottom, shipping 15 goals in the process, more than any other English team ever.

Plus of course there were just so many moments of farce along the way, a six-part saga of chaos, collapse and laughter in the dark. We remember Onana diving out
of the way of the ball in Munich. We remember Onana also diving out of the way of the ball in Istanbul.
</item 90>

<item 91>
Paul Mitchell signed Tottenham and Chelsea superstars, fell out with Daniel Levy and has tailor-made plan for Manchester United (TalkSport,
2023-10-16T21:00:00+00:00)
“Sometimes players need time, they’re human beings, they need to settle, Sonny had a great track record at Hamburg and Leverkusen but there was this narrative
that started to grow internally and externally that he wasn’t a good finisher.

6 Mitchell is becoming an increasingly recognisable face

“I remember telling a coach ‘you’re wrong, his history shows in two different clubs he’s a very astute finisher off both sides’.”

Mitchell remains good friends with Rangnick from their time together at Leipzig, and last season made headlines when he was spotted at a youth team game while
the German was interim coach at Man United.

So astute is Mitchell in his observations, he even laid out a blueprint for United's success while at Monaco.

“I think context is important to measure what Manchester United's current situation is, but I think they do need to get to the point of really putting down what
Manchester United needs to be in the modern game,” he explained.

"We are a long time from the Sir Alex Ferguson era.
</item 91>

<item 92>
Paul Mitchell signed Tottenham and Chelsea superstars, fell out with Daniel Levy and has tailor-made plan for Manchester United (TalkSport,
2023-10-16T21:00:00+00:00)
Almost certain to consult Rangnick before any approach from Ratcliffe, Mitchell may be warned off of a club where long-term thinking hasn’t existed.

But, should Ratcliffe get his man, it could signal exactly the change in fortunes he and every supporter has been hoping for at Manchester United.
</item 92>

<item 93>
Champions League permutations, scenarios: What teams need to qualify from groups for 2023/24 Round of 16 stage (Sporting News, 2023-12-12T21:28:00+00:00)
29 Arsenal 6-0 Lens Dec. 12 Lens 2-1 Sevilla Dec. 12 PSV 1-1 Arsenal

Group C

Team GP W D L GD P Real Madrid (Q) 6 6 0 0 +9 18 Napoli (Q) 6 3 1 2 1 10 Braga 6 1 1 4 -6 4 Union Berlin 6 0 2 4 -4 2

Real Madrid, the 14-time European champions, completed six-wins out of six with a topsy-turvy 3-2 win away to Union Berlin

MORE: Jude Bellingham's incredible stats for Real Madrid this season

That result ruled the Bundesliga side out of the Europa League, a spot Braga claim as consolation after Napoli snuffed out their slim hopes of second place with
a 2-0 win at the Diego Armando Maradona.

Results

Date Fixture/Result Sept.
</item 93>

<item 94>
Manchester United out of Europe after defeat to Bayern Munich (The Independent - Sports, 2023-12-12T22:38:05+00:00)
Harry Kane, for so long billed as a potential United player, didn’t score but did set it up.

This game showed one reason why he is at Germany’s biggest club rather than England’s. His side are through with ease, among the favourites for the competition
even if they do look lacking in a few areas.

Harry Kane’s assist was another reminder of what could have been for United (PA)

Not that you could judge from this game. It was almost a kickabout for them.

Bayern were still having more of the ball and the attacks. This was another tension for Ten Hag to overcome on the night. United were playing in quite a
controlled way when they were going to eventually have to go for it, but Bayern were still getting through that with relative ease.

It meant the team almost looked like they were in two minds, to go with how thoughts were always going to be in Copenhagen. The news came through shortly before
the hour that Lukas Lerager had scored for the Danish side, although it didn’t really change the atmosphere or the energy.
</item 94>

<item 95>
City old boy has final say for Chelsea in eight-goal thriller, supreme Salah leads Liverpool surge (The Roar | Sports Writers Blog, 2023-11-12T20:48:50+00:00)
Sheffield United clawed their way off the bottom of the table with their 1-1 draw at Brighton, while Tomas Soucek grabbed a late winner as West Ham came from
behind at the London Stadium to beat Nottingham Forest 3-2.
</item 95>

<item 96>
Paul Mitchell signed Tottenham and Chelsea superstars, fell out with Daniel Levy and has tailor-made plan for Manchester United (TalkSport,
2023-10-16T21:00:00+00:00)
Already a top tier European owner of OGC Nice, there has been some success, but nothing compared to their French riviera neighbours, where Ratcliffe appears set
to look for inspiration.

Paul Mitchell recently left the principality of Monaco, but he could well be back there in meetings with Ratcliffe who is planning to appoint a sporting
director.

Mitchell fulfilled that role at Monaco after previous stints at Leipzig, Tottenham, Southampton and MK Dons, becoming one of football’s most respected
executives.

A former player in England’s lower leagues, Mitchell was previously linked with Chelsea and Liverpool, and much like Ratcliffe, he’s also from Greater
Manchester.

Starring mainly for Wigan and MK Dons, it was with the latter where Mitchell was moved upstairs, and made his first big move by spotting future England regular
Dele Alli after being named their head of recruitment in 2010.
</item 96>

<item 97>
Chelsea secure last-eight spot after Raheem Sterling sinks Blackburn (The Guardian, 2023-11-01T22:03:18+00:00)
It is no wonder Mauricio Pochettino spends most of his time watching Chelsea on the edge of the touchline with his hands clasped tightly in his pockets and a
tense expression on his face.

Even with his side 2-0 up and cruising against Blackburn thanks to goals from Benoît Badiashile and a rejuvenated Raheem Sterling, the Chelsea manager was a
bundle of nerves throughout what turned out to be a comfortable victory in the end.

But while the lack of cutting edge that has become a hallmark of the Todd Boehly-era in west London still looms large as he prepares for his first return to
table-topping Tottenham on Monday night, Pochettino could take heart from Cole Palmer’s brilliant performance as the former Manchester City forward helped to
dispatch Jon Dahl Tomasson’s inexperienced side.
</item 97>

<item 98>
Paul Mitchell signed Tottenham and Chelsea superstars, fell out with Daniel Levy and has tailor-made plan for Manchester United (TalkSport,
2023-10-16T21:00:00+00:00)
However, names such as Alli, Heung-Min Son, Toby Alderweireld, Eric Dier and Kieran Trippier set the side up for a bright future, before chairman Daniel Levy
got in Mitchell’s way.

Leaving what he called his ‘dream job’ after less than two years, it was reportedly due to Levy’s over-involvement in negotiations and the recruitment process,
something which wasn’t an issue at his next club – Leipzig.

Ralf Rangnick landed Mitchell and more success followed. Signings such as Dani Olmo, Christopher Nkunku and Amadou Haidara again showcased what Mitchell can do
with the shackles off, and again the results followed.

6 Getting Nkunku from PSG was one of Mitchell's biggest coups Credit: Getty

Many of his signings starred in a run to the Champions League semi-finals in 2020, and in 2022 won the club’s first ever trophy with a DFB Pokal.
</item 98>

<item 99>
European roundup: Bellingham helps Real Madrid go top while Bayern draw (The Guardian, 2023-09-30T21:17:47+00:00)
But Martínez opened the scoring in the 62nd minute when he collected Marcus Thuram’s low cross and chipped a finish over Guillermo Ochoa.

skip past newsletter promotion Sign up to Soccer with Jonathan Wilson Free weekly newsletter Jonathan Wilson brings expert analysis on the biggest stories from
European soccer Privacy Notice: Newsletters may contain info about charities, online ads, and content funded by outside parties. For more information see our
Newsletters may contain info about charities, online ads, and content funded by outside parties. For more information see our Privacy Policy . We use Google
reCaptcha to protect our website and the Google Privacy Policy and Terms of Service apply. after newsletter promotion

The substitute Lautaro Martínez converts a penalty against Salernitana. Photograph: Massimo Pica/EPA

Three minutes later Mateusz Legowski’s apparent equaliser was disallowed due to an offside.
</item 99>

<item 100>
European roundup: Bellingham helps Real Madrid go top while Bayern draw (The Guardian, 2023-09-30T21:17:47+00:00)
If you already have the Guardian app, make sure you’re on the most recent version.

In the Guardian app, tap the Menu button at the bottom right, then go to Settings (the gear icon), then Notifications.

Turn on sport notifications. Was this helpful? Thank you for your feedback.

“After the break, we were more compact and certainly more energetic, hungrier and more determined,” Milan’s coach, Stefano Pioli, told DAZN. “That is a great
sign when playing every three days and it was a fully deserved victory.”

Milan suffered a potential injury blow as the midfielder Ruben Loftus-Cheek limped off in the first half. “It would be a shame if we lost Ruben, he felt a
twinge near the groin area,” Pioli said. “Unfortunately, injuries tend to come when players are in good shape.”
</item 100>
=== END ITEM id=6c63774609cca086 ===
