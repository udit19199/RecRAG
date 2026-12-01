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

=== ITEM id=e053e3d52d763c8a ===
Gold sentences and facts:
Sentence 0: Then, on October 17, the U.S. will travel to GEODIS Park in Nashville, Tennessee for a friendly against Ghana.
  Fact 0.0: The U.S. will travel to GEODIS Park in Nashville, Tennessee on October 17.
  Fact 0.1: The U.S. will play a friendly against Ghana at GEODIS Park.
Sentence 1: Fellow import Milton Doyle and Majok Deng each scored 17 for Tasmania, who recorded their second win over Sydney in as many attempts this season.
  Fact 1.0: Milton Doyle is a fellow import.
  Fact 1.1: Majok Deng is a fellow import.
  Fact 1.2: Milton Doyle scored 17 for Tasmania.
  Fact 1.3: Majok Deng scored 17 for Tasmania.
  Fact 1.4: Tasmania recorded their second win over Sydney this season.
  Fact 1.5: Tasmania's second win over Sydney this season came in as many attempts as the team made this season.

Retrieved items:
<item 1>
How U.S. Women’s Soccer Team Lured Emma Hayes Away From Chelsea (The New York Times, 2023-11-15T21:40:47+00:00)
“Of course, I’m disappointed to hear things being said in the press. I want to make sure I maintain my own professionalism in everything I do.”

Advertisement

U.S Soccer’s annual financial reports reveal the salaries of their head coaches and other executives. While Berhalter received a new contract this year, his
previous deal that ran from April 2021 to March 2022, earned him $1.6 million, including $300,000 in bonuses. During that same time, Andonovski earned $446,495,
of which only $50,000 was bonus money. With Hayes expected to earn close to $2 million per year in her deal, this will likely create a knock-on effect for other
international women’s coaches negotiating their next contracts.

U.S. Soccer’s rollout of their new head coach has not been an easy one for the federation’s communications staff, considering that Hayes is essentially
unavailable for any formal ceremonies or media appearances until her time with Chelsea is complete.
</item 1>

<item 2>
What USMNT can expect from Julian Nagelsmann, Germany in first match for new manager (Sporting News, 2023-10-06T20:56:33+00:00)
German national team squad for USA, Mexico friendlies

Pos Player Club Caps Goals GK Oliver Baumann Hoffenheim 0 0 GK Bernd Leno Fulham (ENG) 9 0 GK Marc-Andre ter Stegen Barcelona (SPA) 36 0 GK Kevin Trapp
Eintracht Frankfurt 7 0 DEF Robin Gosens Union Berlin 18 2 DEF Mats Hummels Borussia Dortmund 76 5 DEF David Raum RB Leipzig 18 0 DEF Antonio Rudiger Real
Madrid 62 2 DEF Niklas Sule Borussia Dortmund 47 1 DEF Jonathan Tah Bayer Leverkusen 17 0 DEF Malick Thiaw AC Milan (ITA) 2 0 MID Robert Andrich Bayer
Leverkusen 0 0 MID Julian Brandt Borussia Dortmund 44 3 MID Chris Fuhrich VfB Stuttgart 0 0 MID Leon Goretzka Bayern Munich 53 14 MID Pascal Gross Brighton
(ENG) 2 0 MID Ilkay Gundogan Barcelona
</item 2>

<item 3>
Salah seals emphatic Europa League win for Liverpool against Toulouse (The Guardian, 2023-10-26T21:00:42+00:00)
Aberdeen's hopes of navigating a route through the Conference League group stage suffered a major blow as they threw away a two-goal lead to lose 3-2 against
PAOK Salonika on a rollercoaster night at Pittodrie. Having weathered heavy pressure in a goalless first half, Barry Robson's men found themselves two goals to
the good by the hour mark thanks to Bojan Miovski and Dante Polvara. But a stunning comeback saw the Greek side take three points after goals from substitutes
Kiril Despodov and captain Vieirinha, and a stoppage-time penalty, awarded after a VAR check, from Stefan Schwab. Was this helpful? Thank you for your feedback.

It was soon three when Gravenberch surged through the Toulouse midfield and found Jones. The midfielder’s shot was blocked by Mikkel Desler but rebounded off
Jones into the path of Núñez, who lashed a thumping finish into the roof of Restes’ net.

The second half was memorable mainly for misses.
</item 3>

<item 4>
Watch Argentina vs Paraguay live stream, TV channel, lineups, betting odds for World Cup qualifying match (Sporting News, 2023-10-12T21:11:00+00:00)
Argentina continue their start to CONMEBOL 2026 World Cup qualifying with a home date against Paraguay, the first of two qualifiers for the world champions in
this international break.

Lionel Messi has been dealing with fitness concerns the past few weeks, missing significant time for his club Inter Miami, but he is on the roster and expected
to play a part for the national team. According to a report from Argentina, Messi will not start tonight's match, but he is likely to play much or all of the
second half.

He is helping to usher in a youth movement up front for Argentina, with Julian Alvarez and Alejandro Garnacho considered the future of the forward line. With
Angel Di Maria not fit for duty this month, that will be even more in the spotlight here and in the follow-up in Peru.

Paraguay were not close to qualifying for the last World Cup, unable to reach a FIFA tournament since 2010.
</item 4>

<item 5>
Argentina vs Paraguay live score, result, updates, highlights from CONMEBOL World Cup qualifying (Sporting News, 2023-10-12T23:22:00+00:00)
Before he can get a shot off, he's bumped to the ground, and replay shows he has a clear grievance with the no-call! VAR does not intervene.

ALEXIS MAC ALLISTER, STOP THAT.pic.twitter.com/wlShqa6mqR — Roy Nemer (@RoyNemer) October 12, 2023

34th min: Alvaro Campuzano is whistled for a foul after hip checking Nicolas Tagliafico to the ground, handing Argentina a dangerous free-kick just inside the
attacking third. The call by the official sends both Campuzano and Paraguay manager Daniel Garnero into a frenzy, as neither agree with the decision, but it's
the right call for overly aggressive body positioning.

The chance is wasted, however, as it is easily cleared and Argentina must reset.

30th min: Chance, Argentina! Lautaro Martinez has a vicious shot agonizingly deflected wide!
</item 5>

<item 6>
Jamaica vs Canada live score, result, updates, highlights from CONCACAF Nations League quarterfinal first leg (Sporting News, 2023-11-17T21:48:03+00:00)
Jamaica vs Canada result

Score Goal scorers Jamaica 1 Shamar Nicholson (58) Canada 2 Jonathan David (45 +2), Stephen Eustaquio (85)

Starting lineups:

Jamaica (4-4-2, right to left): Blake (GK) — Leigh, Pinnock, Bernard, Lembikisa — Decordova-Reid, Latibeaudiere, Johnson, Bailey — Antonio, Nicholson

Canada (4-4-2, right to left): Borjan (GK) — Laryea, Vitoria, Miller, Adekugbe — Buchanan, Kone, Eustaquio, Davies — Larin, David

In a game rearranged for Saturday after heavy rain flooded parts of Kingston's Independence Park on Friday, David capitalised on a skilful turn and cross from
Cyle Larin to score his 26th international goal as part of a dominant first half in which his side had four of the five attempts on target.
</item 6>

<item 7>
Jamaica vs Canada live score, result, updates, highlights from CONCACAF Nations League quarterfinal first leg (Sporting News, 2023-11-17T21:48:03+00:00)
Watch:

Jonathan David lights up the scoreboard for Canada! 🇨🇦 pic.twitter.com/bCVlAEQpge — Concacaf Nations League (@CNationsLeague) November 18, 2023

45 mins: Jamaica 0-0 Canada

End-to-end fare. Ethan Pinnock stops Jonathan David from getting a shot away inside the penalty area, and Andre Blake then punches Alphonso Davies' cross clear
from a crowded box.

At the other end, Sam Adekugbe shows strength and speed to stop Trivante Stewart from racing clear onto a long ball.

44 mins: Jamaica 0-0 Canada

Bobby De Cordova-Reid almost set up an opener for Leon Bailey five minutes ago. This time he takes aim himself from a long way out, zipping a shot into Milan
Borjan's arms.

41 mins: Jamaica 0-0 Canada

Milan Borjan is down for an extended period of treatment.
</item 7>

<item 8>
Ange aghast as Spurs suffer ‘unbelievable’ West Ham turnaround – with two of the worst goals you’ll see (The Roar | Sports Writers Blog,
2023-12-07T22:28:31+00:00)
The longer you do it, the harder it gets. I am disappointed, a missed opportunity, we did not grab it.

“The game was there for us to win in the second half. The first half was even and we had them penned in in the second half. We conceded the first goal and it
changed the momentum of the match. Frustrating and a chance missed.”
</item 8>

<item 9>
Who’s the next Gawn, Grundy or Dusty? AFL’s talent guru names top 40 draft prospects and compares them to current stars (The Roar | Sports Writers Blog,
2023-11-15T23:48:27+00:00)
He also impressed for the Australia under-18 team in its second match against Carlton’s VFL side at Marvel Stadium, gathering 26 disposals and six clearances to
claim the medal as his team’s best player.

Weapon: One-touch hands and creativity

AFL player comparison: Touk Miller (Gold Coast Suns)

Advertisement

Ryley Sanders

State: Tasmania

State League Club: Sandringham Dragons

Community Club: North Launceston

Date of Birth: 21/01/05

Height: 185cm

Strong-bodied midfielder who is powerful and courageous in his attack on the ball and the pressure he exerts on the opposition. Strong two-way running is
another feature of his game and was on display in dominating for the Allies at the National Championships, averaging 35 disposals at 80 percent efficiency, 14.5
contested possessions, five clearances and four tackles to win the Larke Medal as the best and fairest player.
</item 9>

<item 10>
NBL Round 5: Harvey hits Hail Mary for Hawks to topple Taipans at the buzzer, Cheatham injured as Sixers upset Breakers (The Roar | Sports Writers Blog,
2023-10-26T21:11:37+00:00)
But we held on.”

NBA and NBL champion Ian Clark top-scored with 19 points, with rookie Kyle Bowen adding a career-best 17 as did Jo Lual-Acuil along with 10 rebounds.

Advertisement

Jack McVeigh led the way for Tasmania with 20 points and seven rebounds, with Jordon Crawford contributing 16 points and four assists, and Milton Doyle 12
points and five assists.

Tasmania coach Scott Roth was philosophical afterwards, having given up 18 offensive rebounds and lost the battle on the glass by 16.

“We got a little uncharacteristic with our shot selection, which was a credit to them,” he said.

“Then they beat us up on the glass. It’s just little things when you get in those kind of games that are going to make the separation points.”
</item 10>

<item 11>
USA vs Germany player ratings: USMNT defensive errors blight positive performance by Pulisic, Weah (Sporting News, 2023-10-14T22:46:31+00:00)
CB: Chris Richards — 4

Statistically, Chris Richards had a pretty good match, missing with just one pass of his 42 attempted and not being beaten at any point by any German attackers.
Yet his lack of volume speaks... well, volumes.

Richards was off the pace for much of his 65 minutes, and failed to get involved as his teammates were beaten repeatedly on the dribble. It was Richards'
positioning that let him down, and he should have been more involved with the U.S. under siege in such an open match.

CB: Tim Ream — 5

Chris Richards often left Tim Ream on an island, and the 36-year-old just could not cope with the waves of German attackers.

The third German goal was emblematic of this lack of chemistry between the two U.S.
</item 11>

<item 12>
Jamaica vs Canada live score, result, updates, highlights from CONCACAF Nations League quarterfinal first leg (Sporting News, 2023-11-17T21:48:03+00:00)
Now would be a great time to end that run and put them within touching distance of Copa America.

85 mins: GOAL – Jamaica 1-2 Canada (Stephen Eustaquio)

Is that a huge goal for Canada?

Richie Laryea charges clear on the right, approaches the penalty area and cuts a perceptive low pass back into the path of the onrushing, unmarked Stephen
Eustaquio, who slots in!

Watch:

Stephen Eustaquio at 85' scores a game-changer for Canada! 😱 pic.twitter.com/fWVK4mOplG — Concacaf Nations League (@CNationsLeague) November 18, 2023

82 mins: Jamaica 1-1 Canada

There's some choreographed dancing going on in the stands involving fans in green shirts carrying yellow pompoms. Cheering scenes.

The official attendance is a little more than 3,500.
</item 12>

<item 13>
USA vs Germany player ratings: USMNT defensive errors blight positive performance by Pulisic, Weah (Sporting News, 2023-10-14T22:46:31+00:00)
Christian Pulisic with an absolute banger 🚀



Watch USA vs. Germany live on TNT or Max 📺 pic.twitter.com/G7t6KxLjFO — B/R Football (@brfootball) October 14, 2023

Player ratings for USMNT substitutes vs Germany

45th min: Luca de la Torre — 5

Brought on to replace Gio Reyna at halftime, Luca de la Torre was unable to stem the German tide, despite being a more defensive-minded option than Reyna in
what should have been a swap to shore up the midfield.

65th min: Cameron Carter-Vickers — 7

With Tim Ream and even Chris Richards struggling at various stages in this match, Cameron Carter-Vickers remains a top-tier center-back in this U.S. player pool
and a clear starter when healthy. He came off the bench due to his recent hamstring troubles, but was stout in his 25 minutes of action.
</item 13>

<item 14>
Argentina vs Paraguay live score, result, updates, highlights from CONMEBOL World Cup qualifying (Sporting News, 2023-10-12T23:22:00+00:00)
💙Mirá Argentina vs Paraguay en https://t.co/GYiXqQWnBq #SomosMundiales #Eliminatorias pic.twitter.com/jHgvF4Nbhu — Televisión Pública (@TV_Publica) October 12,
2023

Kickoff: The match is under way from Buenos Aires! Lionel Messi starts on the bench for Argentina, but should come into the match early in the second half.
We'll see what Lautaro Martinez and Julian Alvarez can do together up front against Paraguay under new management.

Argentina vs Paraguay: Pre-match commentary, analysis, stats, and more

15 mins to kickoff: Darwin Nunez deposited a late penalty for Uruguay to share the points with Colombia in a 2-2 draw.
</item 14>

<item 15>
USA squad for October friendlies 2023: USMNT roster for friendly matches vs Germany, Ghana (Sporting News, 2023-10-04T22:42:00+00:00)
MORE: All players in U.S. national team pool currently playing for a European club

Gio Reyna to make USMNT return under Gregg Berhalter

The ability of Berhalter and Reyna to work together moving forward has been a major talking point since the fallout of their saga after the 2022 World Cup.

Reyna's lack of playing time at the World Cup was exacerbated by the actions of his parents in the weeks that followed, which sparked a domestic violence
investigation of Berhalter before his eventual re-hire as national team head coach.

Now, having recovered from a leg fracture suffered in summer Nations League duty under an interim USMNT head coach, the 20-year-old Borussia Dortmund playmaker
returns to the international fold under Berhalter for the first time.

The USMNT head coach has been forthcoming about the situation, admitting upon his re-hire that the two have a "lot of work to do" but insisting time was needed
to broach the situation.
</item 15>

<item 16>
Who’s the next Gawn, Grundy or Dusty? AFL’s talent guru names top 40 draft prospects and compares them to current stars (The Roar | Sports Writers Blog,
2023-11-15T23:48:27+00:00)
Was also impressive for the Murray Bushrangers in the Coates Talent League, averaging 16 disposals and 3.7 tackles across 10 matches and booted nine goals. His
high natural leap and pace were both prominent at the national Draft Combine with his standing vertical leap of 78cm ranked second overall and his time of 2.96
seconds on the 20m sprint ranked in the top ten.

Weapon: Elusiveness and creativity

AFL player comparison: Tom Papley (Sydney Swans)

Will Graham

State: Queensland

State League Club: Gold Coast Suns Academy

Community Club: Palm Beach Currumbin

Date of Birth: 27/07/05

Height: 186cm

Adapted seamlessly to playing in defence for the Allies after predominantly playing midfield for the Gold Coast Suns Academy.
</item 16>

<item 17>
NBL Round 5: Harvey hits Hail Mary for Hawks to topple Taipans at the buzzer, Cheatham injured as Sixers upset Breakers (The Roar | Sports Writers Blog,
2023-10-26T21:11:37+00:00)
McVeigh (18 points) and Deng (17) gave strong offensive contributions for Tasmania, who lost Marcus Lee for the final few minutes after the starting centre
fouled out.

Taipans import injured in win over Kings

A nasty back injury to first-year import sensation Patrick Miller has marred the Taipans’ otherwise impressive 87-80 win over Sydney at the Cairns Convention
Centre.

Miller, who entered Saturday night’s clash ranked second in the NBL in scoring and fourth in assists, had the hosts in control before an explosive drive to the
bucket ended with him crashing to the floor, 1:09 out from halftime.

The American’s head whip-lashed onto the floor before he got up gingerly and walked slowly to the bench holding his lower back, unable to continue.
</item 17>

<item 18>
Gio Reyna looks good in start for USMNT vs. Germany, but those involved in the finish are punished in 3-1 defeat (Sporting News, 2023-10-14T23:41:07+00:00)
Sergino Dest allowed the ball to deflect off his foot and into dangerous territory at the top of the box, de la Torre became a spectator with a too-great view
and central defender Chris Richards missed two opportunities to shut down the threat. McKennie, central defender Tim Ream and right back Joe Scally all bore
some responsibility for the second.

“When you watch the goals back — I had the opportunity to do that in the coaches’ office — it’s really these fine moments, these split seconds where you need to
be well-positioned, not open up any gaps in your back line,” Berhalter said. “And that’s where it went wrong.”

With the attempt to transform Musah into some semblance of Adams, though, it almost was certain to go wrong. The USMNT conjured a more compelling attack because
of Reyna’s presence, but the ability to control the game went missing.
</item 18>

<item 19>
‘Bleeds green and gold’: Ballsy career-saving call that’s delivered Arnie a record-breaking moment (The Roar | Sports Writers Blog, 2023-11-13T23:01:20+00:00)
His love for the Socceroos and football in Australia is both infectious and inspiring. That energy and passion is a huge element to the way he’s able to lead
and inspire our nation’s best male footballers in some of our sport’s most challenging arenas.

“On behalf of Football Australia, I’d like to congratulate Arnie on everything he’s achieved in reaching this milestone and we look forward to him continuing to
build on what is already an exceptional legacy.”

In a remarkable few weeks last year Arnold went from on the nose to a man revived. Since then he’s been linked to club jobs in Europe but opted to stick around
with the national team.

While national team coaches make important calls every game, Arnold’s record-breaking achievement is conceivably down to one big ballsy call in the playoff
against Peru.
</item 19>

<item 20>
How U.S. Women’s Soccer Team Lured Emma Hayes Away From Chelsea (The New York Times, 2023-11-15T21:40:47+00:00)
Advertisement

The hiring process included multiple rounds of evaluation, with the list of candidates becoming smaller each time. The first pass was driven purely by data,
which was then whittled down to a double-digit list Crocker was considering as of September, and then a final shortlist, which also included Tony Gustavsson,
head coach of Australia. Multiple sources confirmed both Hayes and Gustavsson flew to the U.S. for interviews.

One source who was briefed on the situation said the federation had also checked in on the availability of Sarina Wiegman, despite clear messaging from both the
English FA and Wiegman herself in August. “I’m staying out of it. I’ve heard it (from the press officer) but no, I’m with England and I’m really happy with
England, and I have a contract until 2025,” Wiegman said. A representative from her camp declined to comment for this story.
</item 20>

<item 21>
Jamaica vs Canada live score, result, updates, highlights from CONCACAF Nations League quarterfinal first leg (Sporting News, 2023-11-17T21:48:03+00:00)
We need a full stadium there to give us that support." #CANMNT pic.twitter.com/lwuD0qLvp2 — Canada Soccer (@CanadaSoccerEN) November 18, 2023

The Sporting News followed the rescheduled Jamaica vs Canada match live, providing updates below

Jamaica vs Canada updates from rescheduled CONCACAF Nations League match

Fulltime: Jamaica 1-2 Canada

Canada will reach Copa America 2024 if they preserve their unbeaten record at home to Jamaica on Wednesday!

The hosts are a little unfortunate, having scored an equaliser and held out until five minutes from time, but they now face a huge task to reach the semifinals.

90 mins: Jamaica 1-2 Canada

Good news for Jamaica: there will be six minutes of added time.

87 mins: Jamaica 1-2 Canada

It's been 35 years since Canada have won in Jamaica.
</item 21>

<item 22>
Jamaica vs Canada live score, result, updates, highlights from CONCACAF Nations League quarterfinal first leg (Sporting News, 2023-11-17T21:48:03+00:00)
Here's how Canada start...

1 hour 20 mins to kickoff: A reminder that the winners of this tie will qualify for the 2024 Copa America. They'll have another shot at doing so, though, if
they lose, because the losing quarterfinalists play each other for two remaining slots at the tournament.

1 hour 40 mins to kickoff: The conditions this morning in Jamaica are more promising, if the hosts' latest post on social media is any measure...

Good Morning Jamaica. Just a reminder kick off is at 10:30am.



Come out and cheer on our Boyz.



All patrons who bought tickets will be allowed to enter the Grandstand only.
</item 22>

<item 23>
Argentina vs Paraguay live score, result, updates, highlights from CONMEBOL World Cup qualifying (Sporting News, 2023-10-12T23:22:00+00:00)
That looked painful for the Red Bulls goalie, but he's ok to continue.

It's a bit surprising that Lautaro got away with no booking from that really dangerous decision.

13th min: Chance, Argentina! Oh no, it's a terribly bad miss from Nico Gonzalez. The Argentine winger breaks down the left, and with the Paraguay defense
lagging behind, he's got plenty of room to shoot across the face of goal from a somewhat tight angle.

The "shot" is so bad it's hard to tell if he was trying to put it on frame or square it for a teammate at the back post, but it's a tragic attempt either way,
as there was nobody anywhere close at the far stick to meet it.

9th min: Paraguay get their first attacking move playing long to the striker, but after a few nervy moments the Argentina defense recovers and gets back on the
ball.

4th min: GOAL! ARGENTINA!
</item 23>

<item 24>
What USMNT can expect from Julian Nagelsmann, Germany in first match for new manager (Sporting News, 2023-10-06T20:56:33+00:00)
However, as the 2022/23 season progressed and results weren't as easy to come by, Nagelsmann switched to a 3-2-4-1 formation. This allowed him to deploy the
likes of Alphonso Davies and Kingsley Coman very high up the pitch to provide width, while letting Jamal Musiala and Thomas Muller cook centrally behind a
striker.

That 3-2-4-1 formation is flexible horizontally, as it allows one full-back to push high up the pitch while the other slots in along the back line, and thus
sees the two central No. 10 players alternate pushing wide or pinching in to compensate.

This tactical setup is becoming popular with top-tier coaches across Europe, and has been used at various stages by the likes of Pep Guardiola, Stefano Pioli,
Mikel Arteta, Edin Terzic, and many others.
</item 24>

<item 25>
Jamaica vs Canada live score, result, updates, highlights from CONCACAF Nations League quarterfinal first leg (Sporting News, 2023-11-17T21:48:03+00:00)
Lineups have yet to be announced with the viability of the match still in flux. Here's a reminder of what this match means from a tangible competitive
standpoint, whether it should be played tonight or on a future date.

A reminder of what's on the line for #CANMNT tonight! ⬇️pic.twitter.com/sVfKRZHXMl — Canada Soccer (@CanadaSoccerEN) November 17, 2023

50 mins 1 hour 50 mins to potential kick: **Kickoff has been pushed back another hour**

This was the update we expected, as Canada Soccer have announced that the match will not kick off before at least 9 p.m. ET. However, it does appear more and
more likely that a game will indeed take place tonight. Will it clear up enough to create a playable surface, or has there been too much rain to proceed safely?
We'll find out soon.

Update from Concacaf: KO time has been pushed back another hour.
</item 25>

<item 26>
Craft beer and cheese boxes: Swans tap into something ‘uniquely Sydney’ to draw AFLW crowds | Jack Snape (The Guardian, 2023-10-26T23:42:29+00:00)
But more modest attendances in subsequent games, including two sub-2,000 crowds in Perth, suggest the popularity of the Matildas’ run to the semi-finals has
only had a limited impact on support for domestic women’s sport.

skip past newsletter promotion Sign up to Australia Sport Free newsletter Get a daily roundup of the latest sports news, features and comment from our
Australian sports desk Privacy Notice: Newsletters may contain info about charities, online ads, and content funded by outside parties. For more information see
our Newsletters may contain info about charities, online ads, and content funded by outside parties. For more information see our Privacy Policy . We use Google
reCaptcha to protect our website and the Google Privacy Policy and Terms of Service apply. after newsletter promotion

Livingstone said the “green and gold fever” associated with the Women’s World Cup was a one-off and the AFL has plans in place for long-term growth.
</item 26>

<item 27>
How U.S. Women’s Soccer Team Lured Emma Hayes Away From Chelsea (The New York Times, 2023-11-15T21:40:47+00:00)
Soccer that has continued through the start of November.

Unless the situation changes drastically, Hayes will only have two camps, including four friendlies, with the USWNT ahead of the 2024 Olympics in Paris. She’ll
miss three international windows between Tuesday’s announcement and her planned start date, including the 2024 CONCACAF Gold Cup in February and March.

U.S. Soccer has a plan in place for the transition. Current interim head coach Twila Kilgore will continue in the role through May and will remain as a
permanent assistant coach under Hayes after the swap is complete. U.S. Soccer said that Kilgore and the rest of the technical staff are working on a handoff
plan for Hayes.

“This is a unique situation, but the team is in safe hands with Twila,” Crocker said. “Her stewardship will be crucial during this period as we are focused on
success at the Olympics.
</item 27>

<item 28>
Argentina vs Paraguay live score, result, updates, highlights from CONMEBOL World Cup qualifying (Sporting News, 2023-10-12T23:22:00+00:00)
MORE: Watch Premier League matches live with Fubo in USA | Watch EPL in Canada

TV channel Streaming USA Universo Fubo, Telemundo Deportes en Vivo, Universo NOW UK — — Australia — — Canada — — India — — New Zealand — — Malaysia Astro
Supersport Astro Go, sooka Singapore — — Hong Kong — —

Argentina vs Paraguay betting odds & lines

In Canada, bet CONMEBOL at Sports Interaction: See the latest odds for Argentina vs Paraguay here
</item 28>

<item 29>
Argentina vs Paraguay live score, result, updates, highlights from CONMEBOL World Cup qualifying (Sporting News, 2023-10-12T23:22:00+00:00)
When you realize that the 𝑴𝒖𝒄𝒉𝒂𝒄𝒉𝒐𝒔 are playing football today 😄#ArgentinaNT pic.twitter.com/2QOvI8z9YU — Selección Argentina in English (@AFASeleccionEN)
October 12, 2023

1 hour to kickoff: Lineups are in, and it's exactly as we thought for Argentina, with Lionel Messi on the bench while the duo of Lautaro Martinez and Julian
Alvarez start together for the first time ever. Nicolas Tagliafico retains his left-back spot despite the return of Marcos Acuna.

For Paraguay, however, there's a host of changes. Ivan Ramirez comes in to play right-back for Robert Rojas for just his fourth international cap. The entire
midfield three is swapped out as well, with Mattias Espinoza, Alvaro Campuzano, and Richard Sanchez entering the fray.
</item 29>

<item 30>
What USMNT can expect from Julian Nagelsmann, Germany in first match for new manager (Sporting News, 2023-10-06T20:56:33+00:00)
Along the back, Nagelsmann has oddly selected five center-backs compared to just two natural full-backs in David Raum and Robin Gosens, both left-sided players,
possibly indicating a desire to play a three-CB system, although it's hard to know for sure as Nagelsmann preferred a 4-2-3-1 for much of his club managerial
career.

One of the center-backs present in the squad is Mats Hummels, who has not been called in since 2021 and dropped for the entirety of Hansi Flick's time in
charge. This came at the expense of Hummels' Borussia Dortmund teammate Nico Schlotterbeck.

First national team call-ups were handed to Kevin Behrens of Union Berlin, Chris Fuhrich of Stuttgart, and Robert Andrich of Bayer Leverkusen.
</item 30>

<item 31>
Manchester divided as ten Hag pressure mounts after United Hammered, Ange-ball pays off again as Spurs sink Everton (The Roar | Sports Writers Blog,
2023-12-23T21:19:19+00:00)
What is the style of play, what’s the plan?

“He needs to take a step back, ten Hag, and say what do I need to do with these players I have available in order to first of all stop leaking goals, because
that’s a problem, and secondly, score goals – how do I get the next goal? Four games without a goal, it’s a long time.”

Advertisement

DEADLOCK BROKEN! West Ham lead against Manchester United! ????



That assist from Lucas Paquetá though… ????



Stream LIVE, or on-demand after, here ???? https://t.co/09W1bq24Ur#OptusSport #PL pic.twitter.com/Qqq7zugQmj — Optus Sport (@OptusSport) December 23, 2023

Ten Hag tried to put a positive spin on the performance by claiming to BBC that they were the better side before the first goal.
</item 31>

<item 32>
USA squad for October friendlies 2023: USMNT roster for friendly matches vs Germany, Ghana (Sporting News, 2023-10-04T22:42:00+00:00)
Gregg Berhalter and the U.S. men's national team continue their preparations for the 2024 Copa America and 2026 FIFA World Cup with friendlies against Germany
and Ghana this month.

First, the U.S. will take on Germany in Hartford, Connecticut on October 14. The 15th-ranked Germans are under new management, so the USMNT will serve as the
debut match for new head coach Julian Nagelsmann, the 36-year-old who has been out of a job since departing Bayern Munich back in March.

Most European countries are busy with Euro 2024 qualifying, but the Germans are hosting the tournament and therefore qualify automatically, opening up their
schedule for this friendly match.

Then, on October 17, the U.S. will travel to GEODIS Park in Nashville, Tennessee for a friendly against Ghana. The two nations have a deep history of
contentious matchups, including in three consecutive World Cup tournaments in 2006, 2010, and 2014.
</item 32>

<item 33>
Jamaica vs Canada live score, result, updates, highlights from CONCACAF Nations League quarterfinal first leg (Sporting News, 2023-11-17T21:48:03+00:00)
Bailey is adjudged to have been offside.

1 min: Jamaica 0-0 Canada

Glorious-looking conditions in Kingston this morning, thankfully, with sunshine and a picturesque, tree-filled backdrop to this stadium.

It's a quiet start between these sides, Jamaica in their familiar yellow and green home strip, Canada in dark blue.

20 mins to kickoff: Here's how Canada prepared.

Time to get loose 🏃 pic.twitter.com/fWUbJQQiyp — Canada Soccer (@CanadaSoccerEN) November 18, 2023

40 mins to kickoff: Jamaica's lineup (4-4-2, right to left): Blake (GK) – Leigh, Pinnock, Bernard, Lembikisa – Decordova-Reid, Latibeaudiere, Johnson, Bailey –
Antonio, Nicholson

1 hour to kickoff: Team news!
</item 33>

<item 34>
Gio Reyna looks good in start for USMNT vs. Germany, but those involved in the finish are punished in 3-1 defeat (Sporting News, 2023-10-14T23:41:07+00:00)
Gio Reyna looked sharp in the starting lineup for the United States men’s national team, in all the ways a young man can: his unyielding energy, his surprising
eagerness to cover the whole of the midfield, the periodic flashes of skill when the opportunity presented itself, even the bleach-blond hair that allowed
viewers to spot him in an instant.

There was one substantial element missing from his performance, though, in an immense friendly Saturday against Germany: being able to endure from starting to
finishing.

It was kind of like that for the USMNT as a whole, as they blew an early lead and fell, 3-1, in East Hartford, Conn.

MORE: USMNT undone by errors in loss to Germany

It is quite possible this was the most challenging friendly the U.S.
</item 34>

<item 35>
How U.S. Women’s Soccer Team Lured Emma Hayes Away From Chelsea (The New York Times, 2023-11-15T21:40:47+00:00)
Sporting director Matt Crocker made the final decision to hire Hayes after a search process that began in August, following the team’s surprising exit in the
round of 16 at the World Cup and the subsequent departure of head coach Vlatko Andonovski.

“She has tremendous energy and an insatiable will to win,” U.S. Soccer president Cindy Parlow Cone said in a statement. “Her experience in the USA, her
understanding of our soccer landscape and her appreciation of what it means to coach this team makes her a natural fit for this role and we could not be more
pleased to have her leading our women’s national team forward.”

Though Hayes is seen as one of the world’s top coaches in women’s soccer, the appointment still comes as something of a surprise. Here’s how the deal got done.

Details of the deal

At least part of the surprise surrounding Hayes’ hire – and the six-month runway before she officially takes charge – is down to U.S. Soccer’s own messaging.
</item 35>

<item 36>
Canada vs Jamaica live score, updates, highlights, result from CONCACAF Nations League quarterfinal second leg (Sporting News, 2023-11-21T22:35:30+00:00)
They seem to be deflated by missing the chance to equalise this leg. They need to find something.

52 mins: Canada 1-0 Jamaica, 3-1 aggregate

Been a great start to the half by Jamaica. Constant pressure. Bailey looks dangerous. Canada needs to ride this storm.

48 mins: Canada 1-0 Jamaica, 3-1 aggregate

Bailey strikes the crossbar. The Aston Villa winger's shot hits the underside of the bar, bounces on the line and is cleared. Jamaica appeal in vain that the
ball crossed the line. Ridiculously close to an equaliser.

Second half: Canada 1-0 Jamaica, 3-1 aggregate

We are underway in the second period. Can Jamaica strike early or will it be a Canadian cruise?
</item 36>

<item 37>
The story behind anguished Wallabies star's photo (Wide World Of Sports, 2023-10-07T22:10:40+00:00)
Every match ad free, live and on demand in 4K UHD

The most likely outcome is that Fiji wins easily and the Wallabies will be pushing confirm on their off-season holiday plans.﻿

"We've only got ourselves to blame, we put ourselves in this position," Wallabies centre Samu Kerevi, who was born in Fiji, said after an open training session
in front of 1000 keen locals at the Andrezieux-Boutheon rugby club on Saturday.

"We'll sit down as a team and watch together on Sunday night. I think we understand the situation ... our results and the way we played, we put ourselves in
this position. So the team understands that and we have our belief in anything's possible at the World Cup.
</item 37>

<item 38>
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
</item 38>

<item 39>
Argentina vs Paraguay live score, result, updates, highlights from CONMEBOL World Cup qualifying (Sporting News, 2023-10-12T23:22:00+00:00)
Argentina completely and utterly dominated the first 45 minutes, but have precious little to show for it.

The hosts pummeled Carlos Coronel's net, and while the Red Bulls goalkeeper has made a few saves, it's mostly been Argentina's wastefulness that has seen them
fail to follow up their early opener. Rodrigo de Paul hit the post, Alexis Mac Allister probably should have had a penalty, and Nico Gonzalez has missed a few
great chances from the left.

Overall, Lionel Scaloni will be pleased with his side's performance, but the match hangs in the balance on the scoresheet. In reality, thought, Paraguay need
vast improvement if they are to snatch a result after being meticulously carved to pieces.
</item 39>

<item 40>
Craft beer and cheese boxes: Swans tap into something ‘uniquely Sydney’ to draw AFLW crowds | Jack Snape (The Guardian, 2023-10-26T23:42:29+00:00)
“We’ll continue to keep building the base and keep building the foundations and have it not just strong at year seven, season eight, but strong for generations
to come.”

In a bid to improve the spectacle of the AFLW, the league introduced longer quarters this year and an interchange cap to help increase scoring. The effect,
according to Livingstone, has been positive.

“We’ve increased game time by eight minutes per match, on average, and we’ve had record scores across the rounds,” she said. “Whereas leading into the season we
hadn’t scored more than 100 goals in a round, we’ve regularly been scoring over 100 goals in a round.”

The Swans recorded their highest total last round, in their 14-12-96 to 6-3-39 defeat of the Western Bulldogs, the league’s winless bottom side. Molloy recorded
17 score involvements to set a new AFLW mark.

But Livingstone said the AFL was happy with the level of competition.
</item 40>

<item 41>
Jamaica vs Canada live score, result, updates, highlights from CONCACAF Nations League quarterfinal first leg (Sporting News, 2023-11-17T21:48:03+00:00)
The ousted Nations League quarterfinalists will compete for two more qualification spots, and the calibre of teams in those playoffs is likely to be weaker,
with the USA looking almost certain not to need that route following their 3-0 first-leg win over Trinidad and Tobago.

Eustaquio's first international goal since 2021 also ended Canada's run of two consecutive defeats and gave them a second win in seven matches.

Reaction from Milan Borjan:



"It feels amazing. What the boys did today, in this heat and on this pitch, is unbelievable. We need to come out again and show the brotherhood in Toronto. We
need a full stadium there to give us that support."
</item 41>

<item 42>
Canada vs Jamaica live score, updates, highlights, result from CONCACAF Nations League quarterfinal second leg (Sporting News, 2023-11-21T22:35:30+00:00)
Under the lights 🏟️ pic.twitter.com/PQjPAvTCMD — Canada Soccer (@CanadaSoccerEN) November 21, 2023

What time does Canada vs Jamaica kick-off?

This CONCACAF Nations League quarterfinal second leg at BMO Stadium kicks off on Tuesday, November 21 at 7:30 p.m. local time in Toronto.

Here's how that time translates across the North American regions:

Kickoff time Eastern Time 7:30 p.m. Central Time 6:30 p.m. Mountain Time 5:30 p.m. Pacific Time 4:30 p.m.

Canada vs Jamaica projected lineups & team news

Canada interim head coach Mauro Biello deployed a 4-4-2 against Jamaica in the first leg on the road, but expect him to bring back their more-utilized
three-defender system.
</item 42>

<item 43>
Manchester divided as ten Hag pressure mounts after United Hammered, Ange-ball pays off again as Spurs sink Everton (The Roar | Sports Writers Blog,
2023-12-23T21:19:19+00:00)
Wilson Odobert and Sander Berge scored to lift Burnley off the bottom of the table.

Dominic Solanke scored a hat-trick to earn Bournemouth a 3-2 win at Nottingham Forest and ruin Nuno Espirito Santo’s first game in charge at the City Ground.

Advertisement

Forest, who scored through Anthony Elanga and Chris Wood, had defender Willy Boly controversially sent off in the first half.

They were level until Solanke headed home in the fifth minute of stoppage time.

© AAP
</item 43>

<item 44>
NBL Round 5: Harvey hits Hail Mary for Hawks to topple Taipans at the buzzer, Cheatham injured as Sixers upset Breakers (The Roar | Sports Writers Blog,
2023-10-26T21:11:37+00:00)
The JackJumpers, who trailed by seven at three-quarter time, kept alive their record of winning every fourth term this season, but it wasn’t enough.

Brisbane captain Sobey led from the front as defensive specialist Mitch Norton kept Tasmania’s import Crawford (16 points) relatively quiet until the final
period.

Tyrrell Harrison and Josh Bannan (10 points each) were important for the Bullets, while Chris Smith (11) and Isaac White (10) gave solid contributions off the
bench.

The gut-wrenching loss ended a horror round five for the JackJumpers, who lost at home to Melbourne United before going down to the Bullets.

Advertisement

It left them with a 4-4 record after a strong 4-2 start to the season.
</item 44>

<item 45>
Canada vs Jamaica live score, updates, highlights, result from CONCACAF Nations League quarterfinal second leg (Sporting News, 2023-11-21T22:35:30+00:00)
Can Jamaica strike early or will it be a Canadian cruise?

Halftime: Canada 1-0 Jamaica, 3-1 aggregate

It's been relatively smooth sailing for the Canadians with a single goal giving them a two-goal aggregate advantage. It could have been more goals if it wasn't
for the heroics of Andre Blake. Jamaica are going to need a miracle in the second half. One goal could make the home side nervous.

45 mins: Canada 1-0 Jamaica, 3-1 aggregate

Two minutes of time added on.

45 mins: Canada 1-0 Jamaica, 3-1 aggregate

Wow. Oh so close for Jamaica. Gray cuts in from the left. Delivers a delicious ball through the six-yard box but Nicholson can't quite get his head on the ball.
Inches away from connection there.

43 mins: Canada 1-0 Jamaica, 3-1 aggregate

Jamaica need to get to half-time.
</item 45>

<item 46>
Jamaica vs Canada live score, result, updates, highlights from CONCACAF Nations League quarterfinal first leg (Sporting News, 2023-11-17T21:48:03+00:00)
Which looks like this 😅👇 pic.twitter.com/iPhqIdvgCo — OneSoccer (@onesoccer) November 17, 2023

1 hour to kickoff: Lineups have yet to be released, and the likelihood of this match being played seems to be thinning by the moment. The Canada Soccer social
media admin just went on Instagram Live to show the conditions at Independence Park, and they are apocalyptic. The individual said on the live social media
broadcast that "it's not looking likely" the game will be played.

The @CanadaSoccerEN admin just went live on Instagram to showcase the state of the pitch ahead of tonight’s #CanMNT match😂
</item 46>

<item 47>
Canada vs Jamaica live score, updates, highlights, result from CONCACAF Nations League quarterfinal second leg (Sporting News, 2023-11-21T22:35:30+00:00)
Jamaica's first-ever victory on Canadian soil has seen the Reggae Boyz fight back to reach the CONCACAF Nations League semifinal and qualify for Copa America
2024.

A 3-2 win in the second leg at BMO Field in Toronto allowed Jamaica to progress on away goals after a 4-4 aggregate tie across the two legs.

After Canada opened the scoring through Alphonso Davies they held a comfortable 3-1 aggregate lead, but that advantage eroded in 15 second-half minutes as
Jamaican striker Shamar Nicholson scored a brace, before Fulham attacker Bobby De Cordova-Reid converted the penalty that sealed progression.

Canada will now have to defeat Trinidad and Tobago in a one-off playoff in March to reach the Copa America 2024 tournament to be hosted in the U.S.

MORE: Highlights, recap of Canada's narrow win in the first leg

The Sporting News followed the Canada vs. Jamaica match live, providing score updates, commentary and highlights as they happened.
</item 47>

<item 48>
Watch Argentina vs Paraguay live stream, TV channel, lineups, betting odds for World Cup qualifying match (Sporting News, 2023-10-12T21:11:00+00:00)
However, with the 2026 World Cup field — and by extension, qualifying across all federations — expanding this cycle, Los Guaranies will consider themselves real
contenders for a spot and thus points will be at a premium in every match.

LIVE BLOG: Follow along with updates, highlights, and commentary as Argentina meet Paraguay

Argentina vs Paraguay live stream, TV channel

Following an agreement at the 11th hour of the September international break, broadcast rights for Argentina's home World Cup qualifiers in the United States
have been secured by Telemundo and Univision. That means viewers in the USA can watch this match on Universo, with streaming on Fubo as well as the company's
premium subscription services.

The match is not set to be available globally to regions including Australia, Canada, and the United Kingdom, as CONMEBOL has yet to sell broadcast rights to a
provider in those territories. The match is, however, available on FIFA+ for free in select territories.
</item 48>

<item 49>
How U.S. Women’s Soccer Team Lured Emma Hayes Away From Chelsea (The New York Times, 2023-11-15T21:40:47+00:00)
Chelsea Women had created a frenzy. On Nov. 4, the English club released a statement saying their coach Emma Hayes was leaving at the end of the season to
“pursue a new opportunity outside of the Women’s Super League and club football.” Hayes had just entered her second decade in charge of the club, and few knew
where she would land next.

Advertisement

That same day The Athletic, among others, reported that Hayes’ next job would be with the U.S. women’s national team, leading a four-time World Cup and Olympic
gold medal-winning program into a new era. On Tuesday, U.S. Soccer made her appointment official.

Hayes, who previously won six WSL titles in England, will become the 10th full-time coach of the U.S., but not until her final season with Chelsea is complete
next May.
</item 49>

<item 50>
USA vs Germany player ratings: USMNT defensive errors blight positive performance by Pulisic, Weah (Sporting News, 2023-10-14T22:46:31+00:00)
Matt Turner says no ❌



Watch USA vs. Germany live on TNT or Max 📺 pic.twitter.com/x2HslCk3s2 — B/R Football (@brfootball) October 14, 2023

RB: Joe Scally — 6

Joe Scally was tidy in possession, and while he offered very little in the attack, that was largely by design as they didn't need him on that right side with
Tim Weah cooking.

Scally defended ok, and wasn't guilty of any big mistakes, which is more than most of the other U.S. defenders can say. It wasn't a standout performance by any
means, and the whole back line has some soul searching to do, but others were far more culpable than the Borussia Monchengladbach man.
</item 50>

<item 51>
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
</item 51>

<item 52>
How U.S. Women’s Soccer Team Lured Emma Hayes Away From Chelsea (The New York Times, 2023-11-15T21:40:47+00:00)
Soccer’s own messaging. Crocker, in a September meeting with U.S. reporters along with Cone and U.S. Soccer CEO J.T. Batson, said he hoped to have a new head
coach in place by December.

But the initial contact with Hayes was made a couple of months ago, early into the search, with all three top-level executives from U.S. Soccer involved in
those talks. The trio also described the interview process to journalists in that September meeting – a U.S. soccer statement describes it as involving
“psychometrics and abstract reasoning tests, in-depth discussions of strategy, coaching philosophy and the current player pool, as well as evaluation on the
reactions to pressure, culture-building and interactions with players and staff.” USMNT coach Gregg Berhalter went through a similar process, including an
abstract reasoning test, when he was re-hired by Crocker earlier in 2023.
</item 52>

<item 53>
NBL Round 5: Harvey hits Hail Mary for Hawks to topple Taipans at the buzzer, Cheatham injured as Sixers upset Breakers (The Roar | Sports Writers Blog,
2023-10-26T21:11:37+00:00)
Without Miller running the point, the home side’s offence suddenly looked shaky in the third term as Sydney briefly took the lead on a Hogg triple.

The undermanned Taipans responded with a 15-0 burst either side of three-quarter time, highlighted by Swedish young gun Bobi Klintman’s thunderous dunk down the
middle over rival Next Star Alex Toohey.

Down by 14, Sydney closed the gap to four points before unsportsmanlike fouls against Denzel Valentine and Makuach Maluach ended their revival.

Lamenting “the defensive mistakes that we made”, Kings coach Mahmoud Abdelfattah added: “They made more plays than we did, they got to the 50/50 balls and they
stuck together.

“Kudos to them, they deserved it.”
</item 53>

<item 54>
USA vs Germany player ratings: USMNT defensive errors blight positive performance by Pulisic, Weah (Sporting News, 2023-10-14T22:46:31+00:00)
Dest was lively up front as he combined with Christian Pulisic and worked very well on the ball. He got Mats Hummels booked on a counter-attack and delivered a
few very quality crosses.

Dest was also guilty of some of the game's worst defensive errors. He was completely non-existent as Leroy Sane blazed by him on the first Germany goal, and he
nearly got his team in trouble again right before halftime by holding onto the ball too long after making an interception rather than just clearing it out of
danger. Filling in for Antonee Robinson at left-back rather than his natural right, Germany targeted him on multiple occasions, to great profit.

He had a few good moments guarding Leroy Sane in the second half, but he was a top culprit for Germany's second goal by playing Niklas Fullkrug onside. If the
U.S.
</item 54>

<item 55>
Gio Reyna looks good in start for USMNT vs. Germany, but those involved in the finish are punished in 3-1 defeat (Sporting News, 2023-10-14T23:41:07+00:00)
Even if one can argue he has the skill set to succeed at the No. 6, he did not appear comfortable transitioning on short notice.

MORE: USA vs. Germany player ratings

“Tyler’s a great player. It’s not nice to talk about guys that aren't here, though,” Berhalter told reporters afterward. “I’d rather talk about the guys that
are on the field.”

He didn’t, though, relative to how this group filled Adams’ huge vacancy. He was pleased to talk about the pressure the USMNT applied in the first half,
including a ball played over the top of Germany’s defense to Pulisic early in the game that was stopped by an offside call both player and coach disputed, and
Pulisic’s brilliant goal in the 27th minute that involved him driving to his right and blasting a curving shot while four defenders converged and ace goalkeeper
Marc-Andre Ter Stegen watched it sail into the upper righthand corner.
</item 55>

<item 56>
Jamaica vs Canada live score, result, updates, highlights from CONCACAF Nations League quarterfinal first leg (Sporting News, 2023-11-17T21:48:03+00:00)
The visiting bench celebrate but their exuberance is cooled by an offside flag going up. There will be a VAR check...

54 mins: Jamaica 0-1 Canada

Here's how Jamaica started.

51 mins: Jamaica 0-1 Canada

Canada go close! Jonathan David nears the centre of the penalty area in a central position and lashes a dipping shot towards goal which Andre Blake does well to
tip behind.

48 mins: Jamaica 0-1 Canada

There's a scene that looks better suited to WWE as Richie Laryea and Shamar Nicholson both dive to the floor following a full-throttle tussle for the ball on
the flank.

Referee Mary Penso rushes in to calm the situation down. Jamaica's Nicholson needs to keep his cool, having been booked during the first half.

46 mins: Jamaica 0-1 Canada

Jamaica restart the action!
</item 56>

<item 57>
Canada vs Jamaica live score, updates, highlights, result from CONCACAF Nations League quarterfinal second leg (Sporting News, 2023-11-21T22:35:30+00:00)
It appeared as if Canada had weathered the storm until first-leg hero Stephen Eustaquio's handball in the box allowed De Cordova-Reid to score the winning
penalty with 12 minutes of regulation to play.

Jamaica managed to hold on through nine minutes of stoppage time, despite Gray being given a second yellow card for dissent on 84 minutes.

Canada vs Jamaica live updates, highlights, commentary

Fulltime: Canada 2-3 Jamaica, 4-4 aggregate

Jamaica's first-ever win on Canadian soil sees them advance by away goals to the CONCACAF Nations League semi-final and Copa America 2024. Extraordinary.

95 mins: Canada 2-3 Jamaica, 4-4 aggregate

Canada doing all the attacking but the Jamaican defence is well-organised. Hoilett blasts a shot well over the bar from outside the box.
</item 57>

<item 58>
Canada vs Jamaica live score, updates, highlights, result from CONCACAF Nations League quarterfinal second leg (Sporting News, 2023-11-21T22:35:30+00:00)
Keeps Jamaica in touch in the tie. Buchanan played an enticing ball across the six-yard box, Lowe made a good connection with the slide at the back post but
Blake got his body in the way. Impressive block.

7 mins: Canada 0-0 Jamaica, 2-1 aggregate

Johnson sends in a deep free kick for Jamaica but it's cleared for a corner. The first of the match. Johnson takes the corner but it's poorly delivered and
Canada eventually clear.

4 mins: Canada 0-0 Jamaica, 2-1 aggregate

The home side has started confidently on the ball. It's going to be a tough task for Jamaica. They have never beaten Canada on the road.

Kickoff: Canada 0-0 Jamaica, 2-1 aggregate

We are off and running at BMO Field, Toronto. It's a cold, wet, windy night here.
</item 58>

<item 59>
Jamaica vs Canada live score, result, updates, highlights from CONCACAF Nations League quarterfinal first leg (Sporting News, 2023-11-17T21:48:03+00:00)
🎥: @onesoccer pic.twitter.com/XzBldBSXfX — Canada Soccer (@CanadaSoccerEN) November 17, 2023

2 hours to kickoff: While the Canadian federation is reeling from the departure of John Herdman, one player is happy to see change happen at the top. Central
midfielder Mark-Anthony Kaye had been left out of multiple squads towards the end of Herdman's tenure, and he believes his relationship with the former Canada
head coach was the reason.

Me and John had some really tough conversations where he blatantly told me I wasn’t good enough to be part of the team. That was hard for me to accept,” Kaye
said to Sportsnet, after also posting to social media an honest self-reflection following his New England Revolution's elimination from the MLS playoffs a week
ago.

Heartfelt post by Mark-Anthony Kaye.
</item 59>

<item 60>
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
</item 60>

<item 61>
What USMNT can expect from Julian Nagelsmann, Germany in first match for new manager (Sporting News, 2023-10-06T20:56:33+00:00)
Nagelsmann's dismissal at Bayern Munich came as a shock to much of the European football landscape, as the club had performed exceptionally in the Champions
League and was still very much in the title race, sitting just a point behind Dortmund. Now, with a chance for redemption at the helm of the national team,
Nagelsmann will see his time begin with a friendly against the United States.

MORE: A look at the 23-man squad for Gregg Berhalter as USMNT play Germany & Ghana

Germany squad, players for USA friendly

Julian Nagelsmann will be very familiar with much of the 26-man German national team squad, as five players hail from his former club Bayern Munich, including
critical midfield duo Josh Kimmich and Leon Goretzka, who were instrumental in his setup at Allianz Arena.
</item 61>

<item 62>
Manchester divided as ten Hag pressure mounts after United Hammered, Ange-ball pays off again as Spurs sink Everton (The Roar | Sports Writers Blog,
2023-12-23T21:19:19+00:00)
Stream #PLGoalRush LIVE, or on-demand after, here ???? https://t.co/qE2Kd4Kh3N#OptusSport #PL pic.twitter.com/uRXhc07AAo — Optus Sport (@OptusSport) December
23, 2023

Richarlison scored for a third consecutive match against his old club Everton as Ange Postecoglou’s Tottenham ensured they would be in the EPL top four at
Christmas after a hard-fought 2-1 home win.

Sean Dyche’s visitors crucially had a Dominic Calvert-Lewin effort ruled out by VAR in the 51st minute which could have changed the complexion of the match.

Son Heung-min added to Richarlison’s opener and Andre Gomes scored a later consolation for Everton.

Burnley took all three points with a deserved 2-0 victory over hosts Fulham as Rebecca Welch became the first female referee to take charge of an EPL match.
</item 62>

<item 63>
NBL Round 5: Harvey hits Hail Mary for Hawks to topple Taipans at the buzzer, Cheatham injured as Sixers upset Breakers (The Roar | Sports Writers Blog,
2023-10-26T21:11:37+00:00)
But lapses in concentration threatened to cost the Hawks.

They invited Cairns back into the game by shooting only one of their last nine attempts from the field in the third quarter, having gone almost four minutes
without scoring from the field in the second.

After the break, a free-throw from Sam Waardenburg tied things up, one of nine occasions in the final quarter alone that scores were level.

It took Harvey’s moment of magic to split the sides late.

“I’m really happy for the guys,” Jackomas said.

Advertisement

“It is a bit of a relief, but we need to move on into being a basketball team now, not the team that’s relieved to win.

“I’m really confident in these guys.”

Cheatham injured as 36ers upset Breakers

The New Zealand Breakers face a nervous wait after losing import Zylan Cheatham to a leg injury in the 97-85 upset loss to the Adelaide 36ers.
</item 63>

<item 64>
Argentina vs Paraguay live score, result, updates, highlights from CONMEBOL World Cup qualifying (Sporting News, 2023-10-12T23:22:00+00:00)
1 - Argentina 🇦🇷 superó a Paraguay 🇵🇾 en el primer tiempo en posesión (74% a 26%), remates totales (10 a 2), remates al arco (4 a 0), toques en área rival (17 a
1) y pases acertados (354 a 101). Dominio. — OptaJavier (@OptaJavier) October 12, 2023

Argentina vs Paraguay: First Half

45th min: Chance, Argentina! Nico Gonzalez misses! The hosts break down the right, and Enzo Fernandez has acres of space to shoot at the top of the penalty
area, but instead squares it left to Nico Gonzalez. The Argentina winger also has tons of room to shoot, but he's at a tight angle, and Carlos Coronel's
positioning leaves him with a very small window to aim for.
</item 64>

<item 65>
Watch Argentina vs Paraguay live stream, TV channel, lineups, betting odds for World Cup qualifying match (Sporting News, 2023-10-12T21:11:00+00:00)
Forward Miguel Almiron is Paraguay's most prominent goalscoring threat and is in good form, with three goals in his past five matches for Newcastle United.

Paraguay have questions at goalkeeper, as mainstay Antony Silva has been phased out, leaving three inexperienced internationals currently on the roster. New
York Red Bulls starter Carlos Coronel earned his first two caps in the September matches and he remains in net here. Lionel Messi's Inter Miami teammate Diego
Gomez was named to the Paraguay roster but was forced to withdraw due to injury.

Paraguay starting lineup (5-4-1): C. Coronel (GK) — I. Ramirez, G. Gomez, Balbuena, Alonso, Espinoza — R Sanchez, Campuzano, Almiron, Bareiro — Sosa.

Argentina vs Paraguay betting odds & lines

In Canada, bet CONMEBOL at Sports Interaction: See the latest odds for Argentina vs Paraguay here
</item 65>

<item 66>
Craft beer and cheese boxes: Swans tap into something ‘uniquely Sydney’ to draw AFLW crowds | Jack Snape (The Guardian, 2023-10-26T23:42:29+00:00)
“Even at Henson Park [the Swans’ other home ground in Sydney’s gentrified inner west], they’ve gone to microbreweries in the local area and invited them in, but
also promoted through their clientele to come to the football.”

The Swans forward Bella Smith said the players were proud of the club’s attendance record, and were grateful for the support. “We get there two hours before the
start of the game and the hill [at Henson Park] is bare. When you come out for the first team warm-up, the hill is slowly filling and then by the time the first
bounce gets around, it is full,” she said. “You can hear it, the atmosphere is amazing.”

The average attendance for the AFLW is a little over 2,500 a match this year, tracking approximately on par with previous seasons and with a finals uptick
likely to come.
</item 66>

<item 67>
What USMNT can expect from Julian Nagelsmann, Germany in first match for new manager (Sporting News, 2023-10-06T20:56:33+00:00)
6, especially as Ilkay Gundogan enters the twilight of his career. The new boss will also want to raise Kimmich's level of play back to old heights, as the
ever-present Bayern star has seen his level drop in recent years for both club and country but remains a special talent.

Germany criticized for travel schedule vs USA, Mexico

The DFB has taken significant flak from the German press for their travel to North America to play the United States and Mexico.

There's likely some form of superiority complex involved, with those following the German national team surely miffed that a European giant is traveling across
the globe to meet CONCACAF sides with far thinner World Cup resumes. However, a closer look at their travel schedule does invite some questions as to how
they've made use of the international break.

Most notably, the Germany squad will return to Europe just a single day prior to Borussia Dortmund's first match out of the break, which sees BVB play Werder
Bremen on Friday, October 20.
</item 67>

<item 68>
How U.S. Women’s Soccer Team Lured Emma Hayes Away From Chelsea (The New York Times, 2023-11-15T21:40:47+00:00)
Soccer’s planned combined headquarters and national training facility in Georgia. As of yet, there’s no targeted date set for the move.

Hayes, too, will benefit in ways other than compensation and prestige. She spoke to reporters about looking forward to spending more time with her five-year-old
son, Harry. She has never been to one of his sports days, picked him up from school or taken him to an after-school club and she wants to do that.

The main visible wrinkle in the process was Chelsea’s surprise move of announcing Hayes’ departure on Saturday, Nov. 4. With the contract not yet finalized and
U.S. Soccer board approval still needed, Chelsea issued their statement at 11 a.m. ET in the U.S. in which it noted she would leave at the end of the season “to
pursue a new opportunity outside of the WSL and club football.” The club feared that the news was starting to leak and wanted to share the news on its own.
</item 68>

<item 69>
USA vs Germany player ratings: USMNT defensive errors blight positive performance by Pulisic, Weah (Sporting News, 2023-10-14T22:46:31+00:00)
He was constantly unsure of where he should be as Germany built forward with incisive pace, and he was one of many U.S. players caught unaware on the first-half
Ilkay Gundogan goal.

McKennie didn't put a first-half pass wrong, going 18/18 before the break and 28/30 overall, but his positioning was all wrong out of possession. McKennie was a
sieve as the U.S. midfield was invisible defensively, leaving their defenders completely unshielded, particularly at the top of the penalty area.

It was only a matter of time before the floodgates opened, and that they did after halftime. McKennie was eventually withdrawn in what felt like one of Gregg
Berhalter's only tactical substitutions of the match.
</item 69>

<item 70>
Argentina vs Paraguay live score, result, updates, highlights from CONMEBOL World Cup qualifying (Sporting News, 2023-10-12T23:22:00+00:00)
Had Inter Miami been still in the playoff hunt, with a potential postseason run on the horizon, Argentina might have played it a bit safer with Messi in this
international window. Yet now that his long offseason break is confirmed, Messi may be more aggressive with his minutes here knowing that, after Inter Miami's
final two meaningless regular-season matches, he will only have international breaks to keep him sharp until February.

According to a report earlier today, Messi will not start tonight, but is likely to play much or all of the second half, while Lautaro Martinez and Julian
Alvarez both start a national team match for the first time. World Cup hero Mario Kempes is a big fan of that.

"No deberíamos entrar en la polémica, como pasó con Batistuta y Crespo. Lautaro tuvo un bajón en el Mundial, entró Julián y cambió muchos las cosas, pero ahora
volvió a hacer goles. Y Julián es muy molesto.
</item 70>

<item 71>
Argentina vs Paraguay live score, result, updates, highlights from CONMEBOL World Cup qualifying (Sporting News, 2023-10-12T23:22:00+00:00)
Gomez does well to dispossess Messi, but the Argentine is first back on the loose ball, expertly shielding the ball with his body, and Gomez obliges by barging
in from behind.

With the set-piece, Messi hits the woodwork! Carlos Coronel is helpless to do anything but watch, rooted to the spot, and he sees it sail by him and strike the
outside of the left post!

Gio Lo Celso comes on for Argentina to replace Rodrigo de Paul, who had a very good match.

89th min: As this game sputters towards a conclusion, Emiliano Martinez has set a new national team record for a shutout streak, crossing 609 minutes of play
without conceding a goal. It's an impressive mark nonetheless, but in fairness, he's had almost nothing to do tonight, making just one (admittedly impressive)
save.

Argentina have not conceded a single goal since the 2022 World Cup final. Four minutes of stoppage time are shown.
</item 71>

<item 72>
Argentina vs Paraguay live score, result, updates, highlights from CONMEBOL World Cup qualifying (Sporting News, 2023-10-12T23:22:00+00:00)
Bareiro fouls Romero and gets away with it, and Romero reacts later off the ball by bumping the Paraguay forward, who throws himself dramatically to the turf.
It's the reaction which earns the booking, while Romero is lucky to get away with his brainless moment.

Kickoff: They've begun the second half, and while Lionel Messi has not entered the pitch yet, he's warming up on the touchline and likely to come on soon.
Alexis Mac Allister is fouled from behind just seconds after the restart.

Robert Rojas has come on for Paraguay in the first substitution of the match, entering at right-back for Ivan Ramirez.

HALFTIME: Argentina 1-0 Paraguay

Somehow, some way, Nicolas Otamendi's fourth-minute goal remains the only successful strike of this game so far. Argentina completely and utterly dominated the
first 45 minutes, but have precious little to show for it.
</item 72>

<item 73>
Argentina vs Paraguay live score, result, updates, highlights from CONMEBOL World Cup qualifying (Sporting News, 2023-10-12T23:22:00+00:00)
All told thought, Nicolas Otamendi's early goal was enough to see them through to all three points, as they top Paraguay at home and move to nine points from a
possible nine to start World Cup qualifying.

🏆 #Eliminatorias 🎙️ Rodrigo De Paul: "Creo que estamos en un nivel muy bueno. Nos sentimos cómodos con la manera en la que jugamos. Este último tiempo le
sumamos jerarquía. El primer tiempo que jugamos fue de grandísimo nivel". pic.twitter.com/lXrdMwL0CR — 🇦🇷 Selección Argentina ⭐⭐⭐ (@Argentina) October 13, 2023

Argentina vs Paraguay: Second Half

90+2 min: Chance, Argentina! Argentina have a very dangerous free-kick as Lionel Messi baits Gustavo Gomez into a foul just atop the penalty area in a central
location.
</item 73>

<item 74>
Canada vs Jamaica live score, updates, highlights, result from CONCACAF Nations League quarterfinal second leg (Sporting News, 2023-11-21T22:35:30+00:00)
local (7:30 p.m ET / 4:30 p.m. PT)

Location: BMO Field (Toronto, Canada)

Referee: Cesar Ramos (MEX)

Starting lineups:

Canada (4-4-2): Borjan - Laryea, Miller, Cornelius, Johnston (Millar 84') - Davies, Eustaquio (Russell-Rowe 89'), Kone (Kaye 74'), Buchanan (Hoilett 74') -
Larin (Osorio 74'), David

Jamaica (4-2-3-1): Blake - Leigh (Gray 94'), Pinnock, Lowe, Lembikisa - Johnson, Latibeaudiere (Hector 46') - Bailey (Bernard 90'), Nicholson, De Cordova-Reid -
Gray

It looked like it was going to be a comfortable night for Canada when Davies opened the scoring on 25 minutes after a lung-bursting run.
</item 74>

<item 75>
USA squad for October friendlies 2023: USMNT roster for friendly matches vs Germany, Ghana (Sporting News, 2023-10-04T22:42:00+00:00)
MORE: Breaking down Germany squad, tactics as Julian Nagelsmann debuts as manager

USA roster for October friendlies vs Germany, Ghana

The USMNT squad for the October friendlies was announced on Thursday, October 5. Gregg Berhalter has called in 23 players, which is one fewer than were brought
in for the friendlies against Uzbekistan and Oman last month.

Below is the official 23-man roster for the upcoming October friendlies against Germany and Ghana.

PSV midfielder Malik Tillman was forced to withdraw from the squad due to injury, with Alex Zendejas of Club America named to the roster in his place.

MORE: Tracking every goal scored by Christian Pulisic at new club AC Milan

Pos Name Club Caps Goals GK Ethan Horvath Nott. Forest (ENG) 9 0 GK Matt Turner Nott. Forest (ENG) 33 0 DEF Cameron Carter-Vickers Celtic (SCO) 12 0 DEF Sergino
Dest PSV Eindhoven
</item 75>

<item 76>
Jamaica vs Canada live score, result, updates, highlights from CONCACAF Nations League quarterfinal first leg (Sporting News, 2023-11-17T21:48:03+00:00)
UK and Australia: The match is available to stream via CONCACAF's Go app and YouTube channel.

MORE: MLS Cup playoffs schedule

Jamaica vs Canada betting odds & lines
</item 76>

<item 77>
Craft beer and cheese boxes: Swans tap into something ‘uniquely Sydney’ to draw AFLW crowds | Jack Snape (The Guardian, 2023-10-26T23:42:29+00:00)
But Livingstone said the AFL was happy with the level of competition. “Our ladder, from position five to 13 – there’s only a game separating it. It just shows
that this is a really competitive competition.”
</item 77>

<item 78>
The story behind anguished Wallabies star's photo (Wide World Of Sports, 2023-10-07T22:10:40+00:00)
Oct 8th, 2023

Oct 8th, 2023

S﻿AINT-ETIENNE: The Wallabies will have to endure a more tortuous Sunday night watch than even the worst rom com as their Rugby World Cup fate is decided by
Fiji and Portugal in Toulouse.

Australia will gather together in their plush Saint-Galmier hotel at 9pm local time (6am Monday AEDT) to view what will almost certainly be their World Cup
execution.

The Wallabies are currently sitting second in Pool C but a single bonus point would be enough for Fiji to leapfrog them and advance to the quarter-finals in
Marseille.

Watch all the action from Rugby World Cup 2023 on the home of rugby, Stan Sport.
</item 78>

<item 79>
Jamaica vs Canada live score, result, updates, highlights from CONCACAF Nations League quarterfinal first leg (Sporting News, 2023-11-17T21:48:03+00:00)
To sum it up: oof pic.twitter.com/FRlizvoajM — Alexandre Gangué-Ruzic (@AlexGangueRuzic) November 17, 2023

1 hour 15 mins to kick: The weather in Kingston is torrential, and it's been raining hard for quite some time now. It's at the point where you wonder if this
match will even take place, and there seems to be some initial chatter of it possibly being called off. Postponing international matches is extremely difficult,
but player safety has to be considered.

They will have to make a call soon, as starting lineups are due in 15 minutes.

Okay, remember when we said to bring 10ft x 10ft tarps?
</item 79>

<item 80>
Argentina vs Paraguay live score, result, updates, highlights from CONMEBOL World Cup qualifying (Sporting News, 2023-10-12T23:22:00+00:00)
That means viewers in the USA can watch this match on Universo, with streaming on Fubo as well as the company's premium subscription services.

The match is not set to be available globally to regions including Australia, Canada, and the United Kingdom, as CONMEBOL has yet to sell broadcast rights to a
provider in those territories.

Other territories with broadcast options for this match include Malaysia (Astro Supersport), Argentina (TyC Sports), Brazil (SporTV 2), France (L'Equipe Web),
Spain (Movistar), and Saudi Arabia (SSC).
</item 80>

<item 81>
Jamaica vs Canada live score, result, updates, highlights from CONCACAF Nations League quarterfinal first leg (Sporting News, 2023-11-17T21:48:03+00:00)
The Reggae Boyz went closest before David broke the deadlock, Aston Villa attacker Leon Bailey hitting the post with a shot from Bobby Decordova-Reid's corner.

Nicholson was aghast when his finish was initially ruled out for offside, only for a VAR intervention and pitchside monitor check by referee Mary Penso to
justify Jamaica's celebrations in their technical area.

The Spartak Moscow forward had raced on to Daniel Johnson's quickly taken freekick and converted coolly to give Jamaica hope of extending their unbeaten run to
six matches.

As well as a Copa America berth, the winners in three days' time will advance to the semifinals of the Nations League, where their opponents will be one of
fellow quarterfinalists the USA, Trinidad and Tobago, Honduras, Mexico, Costa Rica and Panama.

FULL TIME: @CanadaSoccerEN 🇨🇦 defeats Jamaica in the first leg of the #CNL Quarter-Finals!
</item 81>

<item 82>
Jamaica vs Canada live score, result, updates, highlights from CONCACAF Nations League quarterfinal first leg (Sporting News, 2023-11-17T21:48:03+00:00)
It's a Concacaf QUARTER-FINAL with Copa América on the LINE! 🔥 pic.twitter.com/sF7P7IkL0v — Canada Soccer (@CanadaSoccerEN) November 17, 2023

1 hour 45 mins to kick: Last time these two teams played, it was a momentous occasion for Canada. Les Rouges ran away as 4-0 winners, qualifying for the 2022
World Cup in the process, their first trip to the big FIFA dance in over 30 years.

#CANMNT's last time out vs. Jamaica 🇯🇲



A convincing 4-0 win as we qualified for the @FIFAWorldCup 💪
</item 82>

<item 83>
Is the Coverage on Taylor Swift and Travis Kelce’s Romance Nothing but Hype or a Pivotal Shift in NFL’s Century-Old Game Plan Towards Global Recognition?
(Essentially Sports, 2023-10-25T21:30:41+00:00)
Revisiting the NBA caricature back in time, the New York Knicks became the first all-Black team in 1979. But their fans made their disapproval very apparent.
“It wasn’t so much New York attitudes, but fans around the league let you know how they felt about you as an opponent and as a Black man as well,” Knicks star
Earl Monroe told Newsday.

USA Today via Reuters May 15, 2021; San Antonio, Texas, USA; Phoenix Suns forward Torrey Craig (12) and San Antonio Spurs forward Keldon Johnson (3) fight for
loose ball as Suns guards Devin Booker (1) and Chris Paul (3) look on in the third quarterat AT&T Center. Mandatory Credit: Scott Wachter-USA TODAY Sports

We could list out all the scandals, fights, and controversies here, but you get the idea.
</item 83>

<item 84>
Canada vs Jamaica live score, updates, highlights, result from CONCACAF Nations League quarterfinal second leg (Sporting News, 2023-11-21T22:35:30+00:00)
Hoilett blasts a shot well over the bar from outside the box.

90 mins: Canada 2-3 Jamaica, 4-4 aggregate

There will be nine minutes of added-on time. As it stands Jamaica are through on away goals. What a result this could be.

88 mins: Canada 2-3 Jamaica, 4-4 aggregate

Canada are dominating with their man advantage. David gets a free header in the six-yard box but it balloons over the bar. That was a decent chance.

84 mins: RED CARD (Demarai Gray) Canada 2-3 Jamaica, 4-4 aggregate

What a brain-fade by Jamaica's Gray. He gets two yellow cards in a minute and is dismissed. He booted the ball away for no reason. Clear second yellow card. Can
they hold on now?

83 mins: Canada 2-3 Jamaica, 4-4 aggregate

What an incredible result this would be for Jamaica.
</item 84>

<item 85>
Comeback kings Richmond take the AFLW points in Cairns (The Age, 2023-10-20T23:51:34+00:00)
Hanks was pivotal for the Demons and starred with 26 disposals, seven tackles and one goal, while her partner in the midfield Olivia Purcell had 28 touches,
five clearances and five tackles. For the Roos, Ash Riddell led the disposal count with 31, while skipper Emma Kearney was crucial in defence. Melbourne’s
Alyssa Bannan is tackled by Lulu Pullar of the Kangaroos. Credit: Getty Hanks said with the state of competition, they just had to take it week by week, but it
was good to get the win. “We knew we were up against the best tonight,” said Hanks. “It’s a nice feeling tonight.”

Lions roar in big battle Meanwhile, on Saturday afternoon, the Brisbane Lions put an end to Adelaide’s unbeaten run with a three-point victory at Brighton Homes
Arena in a top-four thriller, 5.12 (42) to 6.3 (39), in a spectacle worthy of being a final.
</item 85>

<item 86>
Craft beer and cheese boxes: Swans tap into something ‘uniquely Sydney’ to draw AFLW crowds | Jack Snape (The Guardian, 2023-10-26T23:42:29+00:00)
Fans of Australian rules football in the Harbour City have a reputation for being fickle. After a winless campaign in 2022, the Swans – led by ex-Collingwood
player Chloe Molloy – have been competitive this season. The team won their first AFLW match in round one and are within a game of the top eight with two rounds
to play.

But general manager of women’s football at the AFL, Nicole Livingstone, said the Swans’ off-field offering had tapped into something “uniquely Sydney” and
helped make matches more attractive.

“To go to North Sydney Oval and to have quince paste and hand-picked grapes, cheddar cheese and biscuits in a little box that’s got this beautiful wrapping on
it – they’ve really thought about what they’re doing and made it an experience,” she said.
</item 86>

<item 87>
NBL Round 5: Harvey hits Hail Mary for Hawks to topple Taipans at the buzzer, Cheatham injured as Sixers upset Breakers (The Roar | Sports Writers Blog,
2023-10-26T21:11:37+00:00)
But Goulding caught fire to lead United to a 52-51 at the main break.

Defence was key in the second half as both sides tightened up, with Melbourne holding the visitors to just 15 points in the final period.

Travers returned after half-time, finishing with six points and a game-high 11 rebounds.

Advertisement

Ariel Hukporti retained his spot in Melbourne’s starting five ahead of Jo Lual-Acuil Jr and impressed with seven points and 10 rebounds, including four on the
offensive end.

Bullets ride late luck to win over Tasmania

Nathan Sobey has peeled off a game-high 28 points as Brisbane survived a late Tasmania fightback to continue their NBL resurgence with a tense 90-87 win.
</item 87>

<item 88>
Jamaica vs Canada live score, result, updates, highlights from CONCACAF Nations League quarterfinal first leg (Sporting News, 2023-11-17T21:48:03+00:00)
All patrons who bought tickets will be allowed to enter the Grandstand only. Those with scanned tickets will be given appropriate credit to enter.⚽️🇯🇲
pic.twitter.com/Duc0R5tnn4 — Official J.F.F (@jff_football) November 18, 2023

Two hours to kickoff: Hello and welcome to our coverage of this rescheduled game between Jamaica and Canada! Stick with us - heavy rain permitting - for live
updates as the match finally takes place.

UPDATE: Concacaf has rescheduled #CANMNT’s @CNationsLeague match due to adverse weather conditions and it will be played at 10:30AM ET tomorrow morning.
pic.twitter.com/JsTuer642p — Canada Soccer (@CanadaSoccerEN) November 18, 2023

UPDATE (8:35 p.m. ET): Canada Soccer has made the postponement official, as the match will kick at 10:30 a.m.
</item 88>

<item 89>
Gio Reyna looks good in start for USMNT vs. Germany, but those involved in the finish are punished in 3-1 defeat (Sporting News, 2023-10-14T23:41:07+00:00)
So many national team fans sided with Reyna during the controversy that developed as the team competed at last winter's World Cup. They got what they argued for
in this game, but not what they wished.
</item 89>

<item 90>
Jamaica vs Canada live score, result, updates, highlights from CONCACAF Nations League quarterfinal first leg (Sporting News, 2023-11-17T21:48:03+00:00)
33 mins: Jamaica 0-0 Canada

Alphonso Davies has a chance to send in a freekick from a useful position not far from the Jamaica penalty area in the right channel.

His low delivery bobbles through almost everyone before the hosts clear.

30 mins: Jamaica 0-0 Canada

The action resumes with a goalkick to Canada. The game has been played at a ponderous pace at times – you sense these teams need to up the ante if a
breakthrough is to come before the interval, although perhaps both are happy to remain cagey during the early stages of the tie.

27 mins: Jamaica 0-0 Canada

Drinks break time. Jamaica coach Heimir Hallgrimsson is wearing a fetching back-to-front white baseball cap as he offers instructions to Trivante Stewart, among
others.

A man in a marvellous yellow wig and black-and-yellow tracksuit can be seen in the stands, which are somewhat sparsely populated.
</item 90>

<item 91>
Jamaica vs Canada live score, result, updates, highlights from CONCACAF Nations League quarterfinal first leg (Sporting News, 2023-11-17T21:48:03+00:00)
46 mins: Jamaica 0-1 Canada

Jamaica restart the action!

Halftime: Jamaica 0-1 Canada

It wasn't all plain sailing for Canada - especially when Leon Bailey struck a post with a shot - but they are good value for their lead after having 11 of the
16 attempts at goal during that half and four of the five on target.

This would be an excellent result for their prospects of qualifying for Copa America 2024, with the home leg to come for them.

45 mins +2: GOAL – Jamaica 0-1 Canada (Jonathan David)

Canada take the lead! Cyle Larin responds to a bouncing ball inside the box by turning smartly to befuddle his two markers, then scythes a low delivery across
the face of goal.

Jonathan David gratefully gobbles up the opportunity, tapping in at the far post!

Watch:

Jonathan David lights up the scoreboard for Canada!
</item 91>

<item 92>
Comeback kings Richmond take the AFLW points in Cairns (The Age, 2023-10-20T23:51:34+00:00)
Molloy, the Swans’ star off-season recruit, turned on one of the best performances of her career to demolish their injury-hit hosts.

The former Collingwood ace was a class above as she kicked 3.4 from her 28 possessions and played a crucial role in setting up numerous other Sydney goals.
Loading “She [Molloy] was itching to get in there [in the midfield],” Swans coach Scott Gowans said. “We kept her forward deliberately. It was important Chloe
played a good block of time forward so we could have a look at it.” The Blues lost to Greater Western Sydney by two points on Saturday afternoon, denying them
the chance to leapfrog into the top eight, 8.1 (49) to 7.5 (47).

Narrm reclaim top spot Reigning premiers Narrm have reclaimed top spot on the ladder and their position as flag favourites after defeating third-placed North
Melbourne by 23 points at Ikon Park on Saturday night.
</item 92>

<item 93>
Canada vs Jamaica live score, updates, highlights, result from CONCACAF Nations League quarterfinal second leg (Sporting News, 2023-11-21T22:35:30+00:00)
Canada progressing on aggregate as we stand. It's on Jamaica now.

66 mins: GOAL - Canada 1-2 (Shamar Nicholson), 3-3 aggregate

WOW. Jamaica have hit the front and we are even on aggregate. What a counter-attack. Gray sprung clear down the left and his ball was prodded in by Nicholson.
Incredible turnaround. As it stands, extra time is on the table.

62 mins: GOAL - Canada 1-1 Jamaica (Shamar Nicholson), 3-2 aggregate

THEY ARE BACK! Lowe takes the ball away from the Canadian defender. He feeds Nicholson in the box and the big striker smashes the ball home. We have a game now.

57 mins: Canada 1-0 Jamaica, 3-1 aggregate

The match has settled significantly after an early onslaught from Jamaica. They seem to be deflated by missing the chance to equalise this leg.
</item 93>

<item 94>
Craft beer and cheese boxes: Swans tap into something ‘uniquely Sydney’ to draw AFLW crowds | Jack Snape (The Guardian, 2023-10-26T23:42:29+00:00)
But crowds are short of targets that could accelerate the extension of the regular season, which grows from 10 games this year to 12 games by 2025.

5,474 fans were at North Sydney Oval to watch the Swans’ first AFLW victory earlier in the season. Photograph: Jack Snape/The Guardian

The league enjoyed strong attendances in round one, which were partly attributed to the so-called Matildas effect, but some clubs have struggled to attract fans
in large numbers this season. Crowds of less than 1,500 have been recorded in both traditional markets such as Melbourne and Perth, as well as areas targeted
for growth like Blacktown and the Gold Coast.

The A-League Women launched this month with a first round highlighted by a crowd of more than 11,000 in Sydney.
</item 94>

<item 95>
Inter Miami friendly matches for 2024 preseason: Lionel Messi to play Newell's Old Boys, China tour cancelled (Sporting News, 2023-11-30T21:41:00+00:00)
Inter Miami no va a viajar a China. La gira que incluía dos amistosos se cae por temas burocráticos/comerciales. pic.twitter.com/8I0jBxg4Zz — Gastón Edul
(@gastonedul) October 30, 2023

Instead, Inter Miami met NYCFC in a hastily arranged friendly at DRV PNK Stadium on November 10 to honor Lionel Messi's most recent Ballon d'Or. The friendly is
being dubbed the "Noche d'Or" or "Night of Gold" as a nod to his latest achievement.
</item 95>

<item 96>
Who’s the next Gawn, Grundy or Dusty? AFL’s talent guru names top 40 draft prospects and compares them to current stars (The Roar | Sports Writers Blog,
2023-11-15T23:48:27+00:00)
Was also named captain of the All Australian team after leading the Allies to their first title. Caught the eye with a strong performance for the Australia
under-18 team in its representative match against Port Adelaide’s SANFL side and backed it up in the second match against Carlton’s VFL side where he collected
24 disposals to be one of Australia’s best in victory. Finished the year as a back-to-back Coates Talent League premiership player with the Sandringham Dragons
where he averaged 31 disposals across nine matches.
</item 96>

<item 97>
Argentina vs Paraguay live score, result, updates, highlights from CONMEBOL World Cup qualifying (Sporting News, 2023-10-12T23:22:00+00:00)
Lionel Messi's Inter Miami teammate Diego Gomez was named to the Paraguay roster but was forced to withdraw due to injury.

Paraguay starting lineup (5-4-1): C. Coronel (GK) — I. Ramirez, G. Gomez, Balbuena, Alonso, Espinoza — R Sanchez, Campuzano, Almiron, Bareiro — Sosa.

Paraguay subs (12): Rojas (GK), Espinola (GK), R. Rojas, Alderete, Avalos, Sanabria, Villaba, Galarza, M. Rojas, A. Romero, Gimenez, Ojeda.

How to watch Argentina vs Paraguay

Following an agreement at the 11th hour of the September international break, broadcast rights for Argentina's home World Cup qualifiers in the United States
have been secured by Telemundo and Univision.
</item 97>

<item 98>
Inter Miami vs FC Cincinnati live score, result, updates, highlights with Lionel Messi's MLS playoffs on line (Sporting News, 2023-10-07T21:30:00+00:00)
FC Cincinnati are otherwise light on availability concerns, with only a leg injury for Arquimides Ordonez and a long-term injury to young midfielder Stiven
Jimenez to worry about.

Talisman forward Luciano Acosta was partially rested midweek, coming off the bench to score the team's only goal against the Red Bulls in 32 minutes of play, so
he is ready to go as he chases the league's Golden Boot award. Also rested midweek was Alvaro Barreal who leads the team in minutes and also logged just 32 of
them on Wednesday.

FC Cincinnati starting lineup (5-3-2): Celentano (GK) — Arias, Hagglund, Miazga, Murphy, Barreal — Nwobodo, Acosta, Moreno — Vazquez, Santos.

FC Cincinnati subs (9): Kann (GK), Kubo, Mosquera, Angulo, Badji, Pinto, Halsey, Valenzuela, Boupendza.
</item 98>

<item 99>
Argentina vs Paraguay live score, result, updates, highlights from CONMEBOL World Cup qualifying (Sporting News, 2023-10-12T23:22:00+00:00)
Argentina subs (12): Armani (GK), Musso (GK), Quarta, Montiel, Acuna, Ocampos, Paredes, Lo Celso, Pezzella, G. Rodriguez, Garnacho, Messi.

Paraguay head coach Daniel Garnero has rung the changes after falling to Venezuela last time out, making five alterations to that starting lineup. The entire
midfield is swapped out, while Adam Bareiro takes over at striker, earning his debut international cap in place of Gabriel Avalos.

Forward Miguel Almiron is Paraguay's most prominent goalscoring threat and is in good form, with three goals in his past five matches for Newcastle United.

Paraguay have questions at goalkeeper, as mainstay Antony Silva has been phased out, leaving three inexperienced internationals currently on the roster. New
York Red Bulls starter Carlos Coronel earned his first two caps in the September matches and he remains in net here.
</item 99>

<item 100>
USA vs Germany player ratings: USMNT defensive errors blight positive performance by Pulisic, Weah (Sporting News, 2023-10-14T22:46:31+00:00)
While Christian Pulisic starred on the left, Tim Weah was equally devastating down the right, dazzling with electric pace and good link-up.

Weah's biggest moment came when he scorched Robin Gosens on the wing in the first half, knocking it past the German defender and then beating him with
blistering speed to get back on the ball. Weah's statistical haul don't quite do him justice, but he was a threat throughout his 66 minutes of action.

ST: Folarin Balogun — 7

U.S. fans are salivating for Folarin Balogun to get more touches up front, and as Gregg Berhalter foreshadowed pre-match, they made a clear attempt to do that.
Gio Reyna and Tim Weah did the most of the work in that regard,

LW: Christian Pulisic — 9

There's no doubting who remains the most electric and incisive U.S.
</item 100>

<item 101>
Canada vs Jamaica live score, updates, highlights, result from CONCACAF Nations League quarterfinal second leg (Sporting News, 2023-11-21T22:35:30+00:00)
It's a cold, wet, windy night here.

Canada vs Jamaica: Pre-match commentary, analysis, stats, and more

10 min until kickoff: We are edging closer to the start of this match. Can Jamaica overturn a one-goal aggregate deficit on the road?

30 min until kickoff: Jamaica have selected their starting lineup, with Demarai Gray starting as striker in place of the injured Antonio. Leon Bailey and Bobby
De Cordova-Reid start on the wings.

60 min until kickoff: The first XI has been released for Canada. Alphonso Davies and Jonathan David start for the home side.

90 min until kickoff: Jamaica will be without West Ham striker Michail Antonio, who suffered an ACL injury in the first leg.

2 hours until kickoff: Welcome to tonight's coverage of the CONCACAF Nations League quarterfinal between Canada and Jamaica in Toronto.
</item 101>

<item 102>
Jamaica vs Canada live score, result, updates, highlights from CONCACAF Nations League quarterfinal first leg (Sporting News, 2023-11-17T21:48:03+00:00)
ET (7:30 a.m. PT) tomorrow morning .

Nothing else was announced as far as what should happen if the pitch remains water logged. That means one of two things: either the federations haven't sorted
that out yet, or they are looking to keep that in-house as not to risk publicly announce plans for something that never ends up happening.

Here's to hoping that won't be necessary anyways, and tomorrow morning's kickoff can proceed as planned!

UPDATE (8:25 p.m. ET): **GAME POSTPONED UNTIL TOMORROW**

The match has been called off for the evening, and they will try again tomorrow. Journalists have announced that the match has been pushed back until 10:30 a.m.
ET / 7:30 a.m. PT. No official word from the federation yet, but this seems as concrete as ever.

They tried to wait it out tonight, but it just wasn't to be.
</item 102>

<item 103>
‘It happens’: All Blacks defend star centre after spray as Cheika heaps pressure on ‘favourites’ New Zealand (The Roar | Sports Writers Blog,
2023-10-18T20:55:55+00:00)
Advertisement

“In the game in 2020 there were things you could pinpoint. You can’t say that one game means we can do it as there are a lot of games where we haven’t.

“That moment has to be just a part of it. What we have done since then, all the success and failures [matters in our preparation]. The other team are heavy
favourites, everyone is expecting a New Zealand and South Africa final. We just have to focus on what is required.”

Cheika has maintained that his Los Pumas side was too tight earlier in the tournament but has begun to free themselves up since qualifying for the knockout
stages – and rewarding their fans by doing so.

On inspiring the country?

“It’s not easy,” he said.

“We want to inspire not just by our results but by our ambition, by our ability to get back up and overcome obstacles.
</item 103>

<item 104>
Canada vs Jamaica live score, updates, highlights, result from CONCACAF Nations League quarterfinal second leg (Sporting News, 2023-11-21T22:35:30+00:00)
The Bayern star saw his shot saved onto the crossbar before the ball spun in on the goal line.

This gave Canada a 3-1 aggregate lead and if it wasn't for Jamaican stopper Andre Blake, there could have easily been a couple more goals, making two great
saves from Cyle Larin prior to Davies' opener.

However, the home side couldn't get the second goal and Jamaica grew in confidence, particularly after half-time.

In three second-half minutes, the tie was blown apart by two goals from Shamar Nicholson. A Canadian mistake handed the first to him on a plate before Demarai
Gray's individual brilliance set up the second for a tap-in.

With the scoreline 2-1 on the night, the match was destined for extra time and penalties with a 3-3 aggregate.

But Jamaica could barely contemplate possible glory before Ismael Kone's header made it 2-2 on the night and gave Canada a single-goal aggregate advantage.
</item 104>

<item 105>
Argentina vs Paraguay live score, result, updates, highlights from CONMEBOL World Cup qualifying (Sporting News, 2023-10-12T23:22:00+00:00)
Needing a precise finish, Gonzalez comes up empty, dragging it wide across the face of goal. It's not far off, but it's missing the required precision! How have
Argentina not scored a second????

42nd min: Chance, Argentina! RODRIGO DE PAUL HITS THE POST! It's SO close from the Argentine midfielder, who's been very active in the final third! After
cutting onto his left, he brings it back onto his right and unleashes a curler which dances past a diving Carlos Coronel and strikes the inside of the post!

The ball agonizingly careens along the face of goal and skitters away. Just another half-inch more towards the frame and it would have deflected in instead of
out!

41st min: Paraguay are getting extremely frustrated with their lack of attacking possession.
</item 105>

<item 106>
USA vs Germany player ratings: USMNT defensive errors blight positive performance by Pulisic, Weah (Sporting News, 2023-10-14T22:46:31+00:00)
player is, as Christian Pulisic once again backed up his nickname of 'Captain America'. The first half stunner was emblematic of his performance, but beyond
that he constantly proved a threat to German's out-of-position right-back Jonathan Tah.

Pulisic completed 27 of 29 passes, a tidy haul for a player of his attacking intent, and created two chances in addition to getting the goal. His corners remain
awful, and it's a wonder why he is still on duty for that role, but otherwise Pulisic was a menace.

Christian Pulisic with an absolute banger 🚀



Watch USA vs.
</item 106>

<item 107>
Canada vs Jamaica live score, updates, highlights, result from CONCACAF Nations League quarterfinal second leg (Sporting News, 2023-11-21T22:35:30+00:00)
Jamaica's best chance so far.

29 mins: Canada 1-0 Jamaica, 3-1 aggregate

Nicholson finds himself through on goal for Jamaica after the lofted pass but he can only spoon a shot well wide. In any case, the offside flag is raised once
the play is over.

25 mins: GOAL - Canada 1-0 Jamaica (Alphonso Davies), 3-1 aggregate

And there it is. Canada take the lead through Alphonso Davies. The Bayern star initially sprays the ball out wide to David, who plays an inch-perfect pass to
Davies in the six-yard box. Blake blocked Davies' goal-bound effort but it looped up, hit the crossbar and then spun in, with Larin making sure he didn't touch
the ball in case he was offside.

21 mins: Canada 0-0 Jamaica, 2-1 aggregate

Still goalless here at BMO Field.
</item 107>

<item 108>
What USMNT can expect from Julian Nagelsmann, Germany in first match for new manager (Sporting News, 2023-10-06T20:56:33+00:00)
There are no natural right-backs on the roster, meaning he will either have to pidgeonhole a center-back (Antonio Rudiger or Niklas Sule) out wide, sacrifice
Josh Kimmich's presence in midfield to move him back, or move Pascal Gross back. None of those are ideal options.

Whether Nagelsmann deploys a 4-2-3-1 or a 3-2-4-1, the tactical approach will likely remain the same.

Getting the best out of young superstar Jamal Musiala will be one of the most important aspects of Nagelsmann's tenure, as Musiala has blossomed into a
world-class talent at Bayern Munich, but the 20-year-old has just one goal in 23 international caps to this point.

Nagelsmann will also look to introduce a few overlooked players, starting with Robert Andrich who could factor into the midfield setup as a traditional No. 6,
especially as Ilkay Gundogan enters the twilight of his career.
</item 108>

<item 109>
Gio Reyna looks good in start for USMNT vs. Germany, but those involved in the finish are punished in 3-1 defeat (Sporting News, 2023-10-14T23:41:07+00:00)
.@pulisic with a SCREAMER to open the scoring 😱 pic.twitter.com/KlG0oMeNPm — U.S. Men's National Soccer Team (@USMNT) October 14, 2023

“I think we created some problems,” Berhalter said. “And then just the threat we had a lot in the first half was really good. It put Germany on their heels at
times. But to me, it’s also about controlling the tempo of the game, and that’s what we really need to learn.”

It was a victory of sorts for Reyna to play 45 minutes after he’d gone only 27 in his one club appearance this season for Borussia Dortmund. He’d been injured
in June while playing for the U.S. and missed all of preseason training and nearly two months of the Bundesliga season.

“The goal is to send him back to Dortmund in a really good spot,” Berhalter said.
</item 109>

<item 110>
USA squad for October friendlies 2023: USMNT roster for friendly matches vs Germany, Ghana (Sporting News, 2023-10-04T22:42:00+00:00)
With Berhalter having since confirmed the two have broken the ice and talked over the phone, they will now look to move forward without any more personal
conflict.

After the October roster release, Berhalter confirmed that the two spoke "weeks ago" on Zoom, with the U.S. head coach appreciative of Reyna's willingness to
move forward. He spoke that because Reyna has not yet played for his club this season, their goal will be to "get him minutes" so he can build his fitness and
return to Dortmund in the best position possible to begin his club campaign.

Berhalter stated that they see Reyna being able to play three different positions: central midfielder, attacking midfielder, and winger, with further
clarification being his skill-set fitting a "between the lines" style of wide play if he were deployed on the wing, as opposed to one glued to the touchline.
</item 110>

<item 111>
Argentina vs Paraguay live score, result, updates, highlights from CONMEBOL World Cup qualifying (Sporting News, 2023-10-12T23:22:00+00:00)
local (7 p.m. ET / 4 p.m. PT)

Location: Estadio Monumental (Buenos Aires, Argentina)

Referee: Raphael Claus (BRA)

Starting lineups:

Argentina (4-3-3, right to left): 23. E. Martinez (GK) — 21. Molina, 13. Romero, 19. Otamendi, 3. Tagliafico — 7. De Paul, 20. Mac Allister, 8. E. Fernandez
(Paredes, 80') — 9. J. Alvarez (Messi, 53'), 22. L. Martinez, 15. N. Gonzalez.

Paraguay (5-4-1, right to left): 1. C. Coronel (GK) — 14. I. Ramirez (R. Rojas, 46'), 15.
</item 111>

<item 112>
Argentina vs Paraguay live score, result, updates, highlights from CONMEBOL World Cup qualifying (Sporting News, 2023-10-12T23:22:00+00:00)
41st min: Paraguay are getting extremely frustrated with their lack of attacking possession. They get into the final third for the first time in ages, but with
no support, Antonio Bareiro blasts a hopeless effort from a long way out, the shot blocked by his defender who's all over the lone Paraguay striker like white
on rice.

38th min: Chance, Argentina! A deep delivery from way out on the right touchline meets the head of a leaping Nico Gonzalez at the far post, but it's saved well
by Carlos Coronel! The header was from a very tight angle, but the Red Bulls goalkeeper still had work to do as he reacted quickly to stick out his left foot
and make the reflex stop.

36th min: Chance, Argentina! The referee very dramatically waves away a penalty shout from Alexis Mac Allister! A corner is cleared to the Liverpool midfielder
at the top of the penalty area, and he does brilliantly to dribble through multiple defenders.
</item 112>

<item 113>
How U.S. Women’s Soccer Team Lured Emma Hayes Away From Chelsea (The New York Times, 2023-11-15T21:40:47+00:00)
There is the possibility of Hayes retaining a connection to the club via some sort of ambassadorial role, but it’s likely contingent upon a lack of conflict
with the USWNT role and responsibilities. Under American Todd Boehly’s co-ownership, expanding Chelsea’s profile and reach in the U.S. would make sense,
especially with USWNT internationals Catarina Macario and Mia Fishel playing their club football there — and CBS Sports holding WSL rights.

There is, for now, an immediate task for Hayes to focus on. Chelsea faces off against Real Madrid on Wednesday for their first match of the UWCL Champions
League group stage. Her full American arrival will not come for another half a year after that.

(Top photo: Julian Finney/Getty Images)
</item 113>

<item 114>
NBL Round 4: Creek pours in points as Phoenix swamp Sixers, CJ claims Kings didn’t look after DJ (The Roar | Sports Writers Blog, 2023-10-19T21:03:08+00:00)
Gun import Jordon Crawford has exploded late to lead the Tasmania JackJumpers to a club-record score in a 105-95 NBL road win over the defending champion Sydney
Kings.

The American guard opened the final period at Qudos Bank Arena on Sunday with four consecutive three-pointers and scored all of his team’s points on a stunning
14-2 run.

It gave the JackJumpers a game-high 19-point lead and just about put the result to bed after Sydney had lost Jaylin Galloway (shoulder) and Jonah Bolden (fouled
out).

Facebook Twitter Whatsapp Reddit Email Share

The Kings never gave up but could not close the gap as Crawford finished with a game-high 32 points.

Fellow import Milton Doyle and Majok Deng each scored 17 for Tasmania, who recorded their second win over Sydney in as many attempts this season.

“I had a couple of opportunities where I’m open and I shot the ball,” Crawford said.
</item 114>

<item 115>
Jamaica vs Canada live score, result, updates, highlights from CONCACAF Nations League quarterfinal first leg (Sporting News, 2023-11-17T21:48:03+00:00)
The Canada goalkeeper was clutching his left calf.

Shamar Nicholson, who appeared to be the possible culprit, exchanges a hug with Borjan after he rises to his feet but is still booked for his trouble.

39 mins: Jamaica 0-0 Canada

Leon Bailey hits the crossbar! Bobby De Cordova-Reid sends a corner towards the far post, where Bailey beats his man with his run and sends his low first-time
strike against the near post and away.

Jamaica could not have come any closer!

36 mins: Jamaica 0-0 Canada

Canada have had the better of the action since the drinks break. Alphonso Davies fails to beat the first defender with a corner from the right, but Canada find
him in a good position on the same flank again, from where he whips a cross towards Jonathan David at the far post.

The forward loops a header back in the opposite direction, and the backtracking Andre Blake stretches to claim with reasonable ease.
</item 115>

<item 116>
What USMNT can expect from Julian Nagelsmann, Germany in first match for new manager (Sporting News, 2023-10-06T20:56:33+00:00)
There's a choice for Nagelsmann to make up front, as Niklas Fullkrug has been prolific in his short national team stint, but Thomas Muller is an experienced
veteran who is still performing at a high level.

Injuries for Nagelsmann to work around include Serge Gnabry who is out with a broken arm, and Timo Werner who has been touch and go at RB Leipzig with a back
problem.

Germany predicted starting lineup vs. USA (4-2-3-1): ter Stegen (GK) — Kimmich, Rudiger, Sule, Raum — Gundogan, Goretzka — Sane, Musiala, Brandt — Fullkrug.

Germany second-choice lineup (4-2-3-1): Leno (GK) — Gross, Tah, Thiaw, Gosens — Andrich, Kimmich — Hoffman, Wirtz, Fuhrich — Muller.

German national team squad for USA, Mexico friendlies

Pos Player Club Caps Goals GK
</item 116>

<item 117>
Chicago Fire vs Inter Miami live score, result, updates, highlights from Lionel Messi in MLS match (Sporting News, 2023-10-04T23:33:00+00:00)
Additionally, the New York Red Bulls are beating Eastern Conference leaders FC Cincinnati 2-0, a shocking result that has the Red Bulls, for the moment, jump
above Chicago into 11th on 37 points.

This is our kind of party 🥳@Audi I #RBNY pic.twitter.com/252EosDLp2 — New York Red Bulls (@NewYorkRedBulls) October 5, 2023

25 mins to kickoff: While much of the focus has been on Inter Miami, the Chicago Fire are fighting for a playoff spot too. They sit 11th in the table, and could
jump into a postseason position with a victory tonight. A draw could do the trick too if they get help from outside.

“These are the best games to play all the time,” Chicago Fire star Xherdan Shaqiri said Monday in his media availability. “As a player, you want these kinds of
final games and to play for something.
</item 117>

<item 118>
Wullaert Fires Belgium to 3-2 Home Win over England In UEFA Women’s Nations League (Sport Grill, 2023-10-31T21:42:17+00:00)
Alex Greenwood is conscious and talking, and is being monitored by our medical staff. ❤️ — Lionesses (@Lionesses) October 31, 2023

That lengthy delay reignited England’s intensity which paid off as Lucy Bronze drew a 36th minute foul from Marie Detruyer, from which she headed in from
Kelly’s subsequent free-kick two minutes later to restore parity.

Kelly then fired wide in 41st minute as Belgium were forced to substiute De Neves due to injury, which unsettled their defence.

That change further motivated England whilst Belgium’s defence were adjusting to the enforced change, as Bronze’s header a minute later from Keira Walsh’s cross
was fired wide on the rebound by Alessia Russo.

England continued to press and got their reward in the 44th minute as Lauren Hemp was unleashed up the left flank by Walsh, which allowed her to find Kirby on
the pullback to rifle in beyond Evrard to turn the tie around.
</item 118>

<item 119>
NBL Round 5: Harvey hits Hail Mary for Hawks to topple Taipans at the buzzer, Cheatham injured as Sixers upset Breakers (The Roar | Sports Writers Blog,
2023-10-26T21:11:37+00:00)
The JackJumpers opened up on fire, racing to a 17-4 lead inside the opening five minutes including three balls to Crawford and McVeigh, but United soon steadied
and it was the introduction of Lual-Acuil that inspired it.

Melbourne would close the quarter outscoring Tasmania 17 points to four before three-pointers midway through the second stanza from Bowen and Clark put them up
five.

Advertisement

United were still leading 43-42 at halftime, on the back of 11 extra rebounds and 10 second-chance points, before captain Chris Goulding opened his account at
the start of the second half from downtown.

Clark hit his second long ball of the game soon after to push Melbourne’s lead out to nine, his third stretched it to double-figures and Bowen landed two
surprise ones of his own.
</item 119>

<item 120>
Argentina vs Paraguay live score, result, updates, highlights from CONMEBOL World Cup qualifying (Sporting News, 2023-10-12T23:22:00+00:00)
Argentina completely dominated Paraguay from start to finish, both with and without Lionel Messi, and picked up three points in the process, although it was a
bit more nervy than they would have liked at the end.

With Argentina pummeling their CONMEBOL World Cup qualifying opponents in Buenos Aires from the opening whistle, Nicolas Otamendi's fourth-minute goal seemed to
foreshadow a coming onslaught. Yet that was all Argentina would get, and while it was enough for a 1-0 victory, they could have had many, many more.

Lionel Messi came off the bench shortly after halftime, but even he was powerless to change the narrative, hitting the post twice including once directly off a
corner.

Lautaro Martinez, Rodrigo de Paul, and Nico Gonzalez were all very active in the final third and had multiple chances, but none were able to find the
all-important second goal to kill off the match.
</item 120>

<item 121>
Craft beer and cheese boxes: Swans tap into something ‘uniquely Sydney’ to draw AFLW crowds | Jack Snape (The Guardian, 2023-10-26T23:42:29+00:00)
Quince paste and hand-picked grapes have played a part in helping the Sydney Swans launch themselves to the top of the AFLW attendance charts, less than two
years after their first match in the women’s league.

The Swans play their final home match of the regular season this weekend with an average attendance of 4,365 from four games so far – 124 more than the next
best club Adelaide – and a marquee pride match against Collingwood at Henson Park to come on Sunday where a crowd in excess of 4,000 is expected.

The club’s focus has been to target local communities and make match days compelling for fans on and off the field, according to executive GM of marketing at
the Swans, Loretta Johns.

“Our team has put a lot of work into sourcing some wonderful food offerings, entertainment and activities for kids, while we’ve had a local focus in promoting
our games,” she said.

Fans of Australian rules football in the Harbour City have a reputation for being fickle.
</item 121>

<item 122>
Canada vs Jamaica live score, updates, highlights, result from CONCACAF Nations League quarterfinal second leg (Sporting News, 2023-11-21T22:35:30+00:00)
That would allow them to rotate Kamal Miller out, who picked up a yellow card in the first leg, keeping him safe for the semifinals.

In would step Alistair Johnston and Derek Cornelius, with Steven Vitoria retained alongside them.

The only injury absence for Canada at the moment is striker Lucas Cavallini, who withdrew from the squad prior to the two matches, replaced by Jacen
Russell-Rowe.

Canada projected starting lineup (3-5-2): Borjan (GK) — Cornelius, Vitoria, Johnston — Laryea, Eustaquio, Kone, Kaye, Davies — David, Larin.

Jamaica saw star striker Michail Antonio go down with a gutting ACL injury in the first leg, and he now begins a lengthy rehab process. West Ham are reportedly
furious about how it was handled, angered by both the conditions of the pitch in Jamaica and the fact he played another 10 minutes after sustaining the injury.
</item 122>

<item 123>
How U.S. Women’s Soccer Team Lured Emma Hayes Away From Chelsea (The New York Times, 2023-11-15T21:40:47+00:00)
The specifics of how that will work without Hayes’ involvement remain a mystery. It would be understandable for players to feel like they are still auditioning
for an absent director until May rolls around, while still knowing they must perform at the USWNT standard.

Along these same lines, there is at least the suggestion that the federation could be willing to sacrifice coherent preparation for this upcoming Olympic
tournament to focus more on the longer-term project of the 2027 World Cup. That itself represents a marked change from the expectations and pressure of constant
performance and winning that the team is known for.

Is that a good or a bad thing? Perhaps a little bit of both. The USWNT shouldn’t be ruled out of contention for the Olympics by any stretch, but this past
summer’s World Cup did reveal that the problems facing the team are far more foundational than just poor coaching decisions or the strange midfield chemistry.
Balancing realism with the pressure to win feels like a much more sustainable path forward for the USWNT.
</item 123>

<item 124>
The story behind anguished Wallabies star's photo (Wide World Of Sports, 2023-10-07T22:10:40+00:00)
But I don't think people really understand demons, everyone's fights in between.

"Eddie's a human as well and at the end of the day it's a results-driven sport, you know, we need results to get that. But he's committed to us and we love that
about him.

"He hasn't thought about going home, he's thought about how we can contribute best and that's what we've done these last three days. I feel for him, you know,
like as a head coach, you maybe can't show that side of himself.

Eddie Jones and Will Skelton talk at Stade Roger Baudras. (Getty)

"But he's been so strong for us and gives us strength to just be positive. And again, we put ourselves in this situation."

Wide World of Sports also asked Kerevi to deliver a message to disillusioned Wallabies fans.﻿

"I think at home there's so many sports going on and some saying rugby's dying, but rugby's massive here overseas," he said.
</item 124>

<item 125>
‘Bleeds green and gold’: Ballsy career-saving call that’s delivered Arnie a record-breaking moment (The Roar | Sports Writers Blog, 2023-11-13T23:01:20+00:00)
With moments left in extra time against the South Americans, Arnold dragged Mat Ryan and replaced him with Andrew Redmayne – who saved the decisive spot kick
(and also threw his opponents water bottle with cheat sheet attached away from the goal).

Advertisement

Ryan might well have gotten the Socceroos to Qatar, but if Australia had not advanced there’s little chance Arnold would still be their coach today.

And there’s virtually no chance he’ll have to endure a similar level of stress through to the next finals – with FIFA expanding the tournament from 36 to 48
teams meaning eight direct Asian confederation qualifiers will proceed directly instead of four.

Arnold, in his second stint as national team manager, will prowl the technical area for a 59th time on Thursday, taking him clear of Frank Farina.
</item 125>

<item 126>
USA vs Germany player ratings: USMNT defensive errors blight positive performance by Pulisic, Weah (Sporting News, 2023-10-14T22:46:31+00:00)
Pulisic (Paredes, 75').

GK: Matt Turner — 8

The only goal Matt Turner conceded in the first half came on a play Turner initially saved, before being slammed home by Ilkay Gundogan as the rest of the U.S.
defense just stood there and watched.

Turner made a host of excellent saves, and while Germany certainly didn't dazzle in the finishing department, he was a critical part of the U.S. performance as
the defense melted in front of him. The second half was overwhelming for the U.S. back line, and Turner had little answer for the waves of pressure, but he
still made a number of good stops, particularly just after the break with the game still level.

A quality performance from the U.S. goalkeeper, although he could have done better to help marshal a totally scattered defensive line.

Matt Turner says no ❌



Watch USA vs.
</item 126>

<item 127>
‘Bleeds green and gold’: Ballsy career-saving call that’s delivered Arnie a record-breaking moment (The Roar | Sports Writers Blog, 2023-11-13T23:01:20+00:00)
In March last year Graham Arnold seemed a dead man walking – the Socceroos World Cup qualification campaign was lurching towards failure and the manager was
being battered from all sides.

Arnold’s team had finished seven points off automatic qualification for Qatar after a shocking run of one win in seven games left them facing a Asian playoff
against United Arab Emirates and then another against Peru to make the finals.

While rumours swirled and ex-players and fans bayed for his blood, Football Australia took the pragmatic course and stuck by Arnold. It likely had more to do
with the lateness of the hour and financial considerations than any overwhelming faith in Arnie to run around the fortunes.

Facebook Twitter Whatsapp Reddit Email Share

But he did just that with qualification – and an excellent run at the finals – bowing out to the eventual champions Argentina and after nearly taking them to
extra time.
</item 127>

<item 128>
Argentina vs Paraguay live score, result, updates, highlights from CONMEBOL World Cup qualifying (Sporting News, 2023-10-12T23:22:00+00:00)
Y Julián es muy molesto. Corre y marca. Son dos grandes 9".



🗣️ Mario Kempes, en @TyCSports. pic.twitter.com/SIFzdIfrM9 — TR SPORTS ®️ (@trsports_) October 11, 2023

Argentina vs Paraguay starting lineups & team news

Argentina head coach Lionel Scaloni named a bloated 36-man squad for the matches against Paraguay and Peru this month, but Angel Di Maria, Paulo Dybala, and
Juan Foyth were forced to withdraw due to injury. Lisandro Martinez is also unavailable after having to undergo another foot operation.

Now that Inter Miami's playoff run is officially over, Argentina can feel a little better about deploying Lionel Messi at full 90-minute use despite his recent
fitness issues, knowing his club season is nearly over and he'll have months of rest upcoming.
</item 128>

<item 129>
Chicago Fire vs Inter Miami live score, result, updates, highlights from Lionel Messi in MLS match (Sporting News, 2023-10-04T23:33:00+00:00)
Without Lionel Messi, Inter Miami have looked exceedingly mortal. They put in a 90-minute performance littered with individual mistakes, and the Chicago Fire
made them pay, winning 4-1 via braces from Xherdan Shaqiri and substitute Maren Haile-Selassie.

The result boosts Chicago’s postseason hopes significantly, moving them into a playoff position in the Eastern Conference standings.

Inter Miami’s playoff hopes, conversely, are now on life support, needing to win out in their final three games and get outside help. The club is winless in
four games with Messi out injured, and it has seen their chances at a postseason berth nearly evaporate.

Shaqiri’s brace was the biggest talking point for the hosts, as the former Liverpool midfielder has not always been at his best since joining MLS, but in front
of a record Chicago Fire crowd at Soldier Field, he rose to the occasion.

The Sporting News followed the Chicago Fire vs. Inter Miami match live, providing score updates, commentary and highlights as they happened.
</item 129>

<item 130>
Inter Miami friendly matches for 2024 preseason: Lionel Messi to play Newell's Old Boys, China tour cancelled (Sporting News, 2023-11-30T21:41:00+00:00)
Spain's World Cup-winning midfielder spent five years with Vissel Kobe after spending his entire club career until that point with Barcelona, where he played
alongside Messi, Sergio Busquets and Jordi Alba during an era of astonishing success in Catalonia.

"Vissel Kobe is a powerhouse club in Asia coming off of a historic season after winning the J1 League, so we're thrilled about this opportunity to sharpen our
team in a match like this one. We continue to look for the best ways to prepare for 2024, and feel confident this match and this tour will help us do that,"
said Chief Soccer Officer and Sporting Director Chris Henderson.

Boyhood Messi club to face Inter Miami in USA

After their Asia trip, Inter Miami will host a friendly at DRV PNK Stadium against Newell's Old Boys.

The team from Argentina hold a special place in the heart of Messi and Martino.
</item 130>

<item 131>
How U.S. Women’s Soccer Team Lured Emma Hayes Away From Chelsea (The New York Times, 2023-11-15T21:40:47+00:00)
GO DEEPER USWNT's Emma Hayes hire could create a problem in preparation for the Olympics

What’s next for Chelsea?

Questions surrounding Hayes’ future have cropped up previously in her tenure at Chelsea. She was linked to several jobs in the men’s English Football League in
the past and has always been interested in managing Spain’s national team, although there was never an official conversation with Spain’s federation. So it was
a question of when, not if, Hayes would leave. Still, news of her decision came as a shock to her staff and players.

A few staff members were told on the morning of Nov. 4 before Chelsea’s away game at Aston Villa kicked off at 12.30 p.m. UK time. Most of the other staff
members found out with the players in the post-match meeting minutes before the official club statement, which Hayes had no hand in writing and did not even see
before publication, was released at 3 p.m.
</item 131>

<item 132>
England thrash Scotland but cannot avoid Team GB Olympic heartbreak (The Guardian, 2023-12-05T21:56:19+00:00)
That rare foray forward was urged on by a vocal Scotland crowd, in which interesting conversations could be heard. After Lauren Hemp raced free on the right a
hopeful “Come on Lauren” was met with a thick, cheery Scottish “Shut up!” behind the press box.

If it was friendly in the stands it was far less so on the pitch. England went close to a second, with the Dutch having taken the lead against Belgium, when
James weaved into the box before delivering to Hemp at the far post who lashed her effort off the base of a post from close range.

skip past newsletter promotion Sign up to Moving the Goalposts Free weekly newsletter No topic is too small or too big for us to cover as we deliver a weekly
roundup of the wonderful world of women’s football Privacy Notice: Newsletters may contain info about charities, online ads, and content funded by outside
parties. For more information see our Newsletters may contain info about charities, online ads, and content funded by outside parties. For more information see
our Privacy Policy .
</item 132>

<item 133>
Gio Reyna looks good in start for USMNT vs. Germany, but those involved in the finish are punished in 3-1 defeat (Sporting News, 2023-10-14T23:41:07+00:00)
“I think he played a good game, showed his quality. I think everyone in the first half played well. So it was good to see him, good to have him on the field.”

It was not good to not have him on the field, because the collapse from a 1-1 halftime tie not only followed Reyna’s departure, but probably was connected. The
U.S. was able to threaten the opposing goal enough with Reyna on the field to cause the opposition to concern itself with defending more often than it
preferred. Replacement Luca de la Torre dulled the attack and did nothing to dissuade Germany’s rampage toward the American net.

There was plenty of blame to be shared on the goals by Niclas Fullkrug in the 58th minute and Jamal Musiala three minutes later.
</item 133>

<item 134>
USA vs Germany player ratings: USMNT defensive errors blight positive performance by Pulisic, Weah (Sporting News, 2023-10-14T22:46:31+00:00)
The third German goal was emblematic of this lack of chemistry between the two U.S. center-backs: Richards stepped up to guard a free Niklas Fullkrug who got by
Sergino Dest, and Ream was unaware as that left Leroy Sane free on goal himself. These two just didn't have it, and Ream was powerless to pick up the slack.

Jamal Musiala dances through the USA defense and Germany lead 3-1 😮‍💨



Watch USA vs. Germany live on TNT or Max 📺 pic.twitter.com/PdjsjkObZR — B/R Football (@brfootball) October 14, 2023

LB: Sergino Dest — 4

If it were possible to give Sergino Dest two different scores, one for the attacking half and one for the defensive half, we'd do it, but that's not how this
works.
</item 134>

<item 135>
Argentina vs Paraguay live score, result, updates, highlights from CONMEBOL World Cup qualifying (Sporting News, 2023-10-12T23:22:00+00:00)
🗣️ Daniel Garnero. pic.twitter.com/yj53M0oTWp — VarskySports (@VarskySports) October 11, 2023

45 mins to kickoff: This is a really big match for Lautaro Martinez. He's had an outstanding start to the Serie A season with Inter, scoring 11 goals in 10
matches, but since slumping in the World Cup, he's yet to recover his national team place.

With Lionel Messi reportedly set to come off the bench at halftime, he will have a short leash tonight with which to break his 11-match scoreless streak at the
international level. Time is running out for Lautaro to prove he is still a viable selection option for Lionel Scaloni.
</item 135>

<item 136>
Jamaica vs Canada live score, result, updates, highlights from CONCACAF Nations League quarterfinal first leg (Sporting News, 2023-11-17T21:48:03+00:00)
Jamaica lineup (4-4-2, right to left): Blake (GK) – Leigh, Pinnock, Bernard, Lembikisa – Decordova-Reid, Latibeaudiere, Johnson, Bailey – Antonio, Nicholson

Attacking midfielder Liam Millar was out with a calf injury for Canada, whose interim head coach Biello says his players are on a "mission" to progress.

"We know that these matches ​will be​ against a solid opponent in difficult conditions," Biello added. "That is why ​ we decided on an experienced and seasoned
group of players who are used to high-pressure games.”
</item 136>

<item 137>
Canada vs Jamaica live score, updates, highlights, result from CONCACAF Nations League quarterfinal second leg (Sporting News, 2023-11-21T22:35:30+00:00)
Antonio was replaced by Salernitana striker Trivante Stewart, but he struggled and was himself withdrawn in the 81st minute. Demarai Gray could step in, but he
himself is struggling for fitness, and while he remains with the team he was not part of the first leg matchday squad. Another option is Colorado Switchbacks
forward Romario Williams, who scored 15 goals in 29 USL Championship matches this season.

Other injuries for Jamaica to contend with include Cory Burke and Amari'i Bell, who both miss out on this international window.

Jamaica projected starting lineup (4-3-3): Blake (GK) — Leigh, Bernard, Pinnock, Lembikisa — Latibeaudiere, D. Johnson, Bailey — Reid, Nicholson, R. Williams.
</item 137>

<item 138>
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
</item 138>

<item 139>
Jamaica vs Canada live score, result, updates, highlights from CONCACAF Nations League quarterfinal first leg (Sporting News, 2023-11-17T21:48:03+00:00)
Reaction from Steven Vitoria:



"It feels great to get our first win here in 35 years. It wasn't easy, far from it. Still a lot to be done but we're one step closer to where we want to
go."#CANMNT pic.twitter.com/3YYwSNCgFm — Canada Soccer (@CanadaSoccerEN) November 18, 2023

Lille striker David had two promising early opportunities, poking a shot into Milan Borjan's arms under pressure from two markers and applying a looping header
to an Alphonso Davies cross, forcing the goalkeeper to backpedal and claim.

Even if they are knocked out on Wednesday, there will be another chance for the losers of the tie to reach the Copa America.
</item 139>

<item 140>
Argentina vs Paraguay live score, result, updates, highlights from CONMEBOL World Cup qualifying (Sporting News, 2023-10-12T23:22:00+00:00)
¡El Comandante! Ante la ausencia de Di María y de confirmarse la presencia de Messi en el banco de los suplentes, Nicolás Otamendi sería el capitán de
#Argentina 🇦🇷 en el duelo de esta noche contra #Paraguay 🇵🇾. pic.twitter.com/eMwOg5agu2 — ESPN Fútbol Argentina (@ESPNFutbolArg) October 12, 2023

1 hour 45 mins to kick: There was a rumor that Lionel Messi could be headed to Barcelona on loan to cover the gap left by Inter Miami's failure to qualify for
the MLS playoffs, but the rumor never made much sense, and it's been squashed on numerous fronts.

Inter Miami coach Gerardo Martino made light of the rumor in his post-match press conference over the weekend after defeat to FC Cincinnati left them
mathematically eliminated, saying that he'd only go to Spain "for fun."
</item 140>

<item 141>
Gio Reyna looks good in start for USMNT vs. Germany, but those involved in the finish are punished in 3-1 defeat (Sporting News, 2023-10-14T23:41:07+00:00)
The decision about how to replace Adams in the formation was complex — too much so to be resolved in one afternoon.

Reyna was exceptional throughout the first half: less influential than he might have been if given greater access to the ball but evincing a welcome taste for
covering ground to become helpful on defense or to retrieve the ball and launch an attack. Weston McKennie was his typical self, particularly when he could
connect with star winger Christian Pulisic along the left side.

Young Yunus Musah was deployed in the defensive midfield role, and it did not work. Whenever Germany were able to quell an American surge in the first half and
regain possession, they plowed with ease through through the center of the park. He is elite at maintaining possession when operating as a box-to-box
midfielder, and lately his club play, with Pulisic at AC Milan, has seen Musah in more of an attacking role.
</item 141>

<item 142>
Watch Argentina vs Paraguay live stream, TV channel, lineups, betting odds for World Cup qualifying match (Sporting News, 2023-10-12T21:11:00+00:00)
SGT New Zealand Fri, Oct. 13 11 a.m. NZST

Argentina vs Paraguay starting lineups & team news

Argentina head coach Lionel Scaloni named a bloated 36-man squad for the matches against Paraguay and Peru this month, but Angel Di Maria, Paulo Dybala, and
Juan Foyth were forced to withdraw due to injury. Lisandro Martinez is also unavailable after having to undergo another foot operation.

Now that Inter Miami's playoff run is officially over, Argentina can feel a little better about deploying Lionel Messi at full 90-minute use despite his recent
fitness issues, knowing his club season is nearly over and he'll have months of rest upcoming. Messi missed the last match against Bolivia, and missed four
Inter Miami games after, but he returned for a half-hour of action in their final fixture before the international break. However, he doesn't start, but is
reportedly fit enough to come off the bench for most or all of the second half.
</item 142>

<item 143>
Jamaica vs Canada live score, result, updates, highlights from CONCACAF Nations League quarterfinal first leg (Sporting News, 2023-11-17T21:48:03+00:00)
🔚 pic.twitter.com/jSis5C72tj — Concacaf Nations League (@CNationsLeague) November 18, 2023

How can Canada qualify for the Copa America 2024?

The Rouges' task is now ostensibly straightforward: avoid defeat against Jamaica and they will be competing alongside the likes of reigning champions Argentina
at the Copa America in the US when it starts in June.

Jamaica have never won in Canada, although they showed enough here — in sunshine, mercifully, following the postponement of the game in torrential conditions
the previous night — to suggest they could spring an upset.

Their task will be made harder by the probable absence of Michail Antonio, while Bailey could not match speed and timing with accurate finishes when presented
with good early chances.

West Ham United forward Antonio immediately signalled for treatment before limping down the tunnel with a possible hamstring injury during the first half.

Reaction from Steven Vitoria:
</item 143>

<item 144>
NBL Round 5: Harvey hits Hail Mary for Hawks to topple Taipans at the buzzer, Cheatham injured as Sixers upset Breakers (The Roar | Sports Writers Blog,
2023-10-26T21:11:37+00:00)
Despite being without star big Aron Baynes (suspended) and import guard Shannon Scott (hamstring), the Bullets soared to a second straight victory on Sunday and
snapped a quirky streak in the process.

It was their first win after seven straight losses in Sunday fixtures, in a run that dates back to last season.

Far more importantly, the result levelled Brisbane’s current season record at 4-4 after five rounds.

But it didn’t come easily as fourth-quarter specialists Tasmania trimmed a seven-point deficit back to a single point when Majok Deng drove to the rack with 34
seconds remaining.

Advertisement

The two sides traded blows in the dying stages and the JackJumpers almost sent the game to overtime when they pinched Sam McDaniel’s inbounds pass on the final
play.

Jack McVeigh got a hand in to force the turnover and Tasmania found Jordon Crawford, but his decent look at an attempted game-leveller rimmed out.
</item 144>

<item 145>
Argentina vs Paraguay live score, result, updates, highlights from CONMEBOL World Cup qualifying (Sporting News, 2023-10-12T23:22:00+00:00)
Meanwhile, Fabrizio Romano also shot it down from a journalistic standpoint.

There isn't enough of a break for him to reasonably integrate with Barcelona, and at 36 years old he's sure to welcome the extended time off.

Tata Martino on rumors of Messi playing on loan with Barcelona this winter:



"Is he going for fun? Maybe he's going to visit Barcelona. Other than that, I don't know anything else about it." pic.twitter.com/qJwoJOwkC6 — Felipe Cárdenas
(@FelipeCar) October 8, 2023

2 hours to kickoff: Lionel Messi's club Inter Miami were eliminated from MLS playoff contention after their latest defeat, a 1-0 loss to FC Cincinnati last
weekend. Messi had missed the previous four matches but returned to the field for the final 30 minutes. He was powerless to turn the tide of the game, after
Inter Miami had missed so many gilt-edged chances in the first half.
</item 145>

<item 146>
What USMNT can expect from Julian Nagelsmann, Germany in first match for new manager (Sporting News, 2023-10-06T20:56:33+00:00)
In either setup, the forward line will shift horizontally to allow a midfield player to drive into space, and given options once halted to either play into the
crowded forward line or release a bombing full-back to the off side, both of which can stretch or confuse an opponent's defensive unit.

Having spent time in the Red Bull system, Nagelsmann also deploys a complicated press that, like Gregg Berhalter, starts with the lone central striker. The goal
is to force the opponent to play the ball into overload traps out wide, or if the opponent plays centrally, a defensive midfielder would step up at the base of
a diamond (with two midfielders on the sides and the striker at the top) which would overwhelm an opposition midfield trio.

How will Germany play under Julian Nagelsmann?

The question, now, is how all this will translate to the German national team.

Looking at Julian Nagelsmann's first squad of 26 players, the biggest question is which formation he will play.
</item 146>

<item 147>
Jamaica vs Canada live score, result, updates, highlights from CONCACAF Nations League quarterfinal first leg (Sporting News, 2023-11-17T21:48:03+00:00)
24 mins: Jamaica 0-0 Canada

Substitute Trivante Stewart turns and tries his luck from distance for Jamaica, to no avail.

These sides are yet to find their range yet.

21 mins: Jamaica 0-0 Canada

Ismael Kone sends a fierce shot from outside the penalty area wide for Canada.

Trivante Stewart has replaced Jamaica's Michail Antonio, who limped off a few minutes ago.

18 mins: Jamaica 0-0 Canada

Bad news for West Ham United fans: Michail Antonio is down for an extended period of time and asks to be substituted.

He eventually rises to his feet and hobbles down the tunnel, accompanied by medical staff. Speculatively, that could be a hamstring issue.

15 mins: Jamaica 0-0 Canada

Leon Bailey should have scored for Jamaica again! An aerial ball down the flank bounces kindly for the Aston Villa attacker inside the penalty area on the left,
deceiving Steven Vitoria.
</item 147>

<item 148>
Wullaert Fires Belgium to 3-2 Home Win over England In UEFA Women’s Nations League (Sport Grill, 2023-10-31T21:42:17+00:00)
Grace Clinton, Rachel Daly, Maya Le Tissier, Ellie Roebuck, Jess Park, Khiara Keating

Referee – Esther Staubli (Switzerland)

Like this: Like Loading...
</item 148>

<item 149>
Canada vs Jamaica live score, updates, highlights, result from CONCACAF Nations League quarterfinal second leg (Sporting News, 2023-11-21T22:35:30+00:00)
Especially when Canada were cruising with a 3-1 aggregate lead until the 62nd minute.

78 mins: GOAL - Canada 2-3 Jamaica (Bobby De Cordova-Reid), 4-4 aggregate

Jamaica are going through as it stands on away goals. The Fulham attacker converts from the spot after a handball from Eustaquio and they are back in front on
the night.

74 mins: Canada 2-2 Jamaica, 4-3 aggregate

Triple change for Canada. Junior Hoilett, Jonathan Osorio and Mark Kaye come on for Cyle Larin, Ismael Larin and Tajon Buchanan.

69 mins: GOAL - Canada 2-2 (Ismael Kone), 4-3 aggregate

Canada strike back. What an absolute rollercoaster. Davies floats in a deft cross and Kone's redirects it over Blake to send the crowd wild.
</item 149>

<item 150>
Canada vs Jamaica live score, updates, highlights, result from CONCACAF Nations League quarterfinal second leg (Sporting News, 2023-11-21T22:35:30+00:00)
Canada look the more dangerous team with Jamaica threatening sporadically.

15 mins: Canada 0-0 Jamaica, 2-1 aggregate

Another save from Blake. This one might be the pick of the bunch. David pokes the ball to Larin in the six-yard box, but his low shot hits the body of Blake,
who is in the right position once again. Only looks like a matter of time until Canada open the scoring.

12 mins: Canada 0-0 Jamaica, 2-1 aggregate

Buchanan plays a lovely ball over the top to Larin. The Canadian striker is through on goal. He muscles his way through but the shot is saved by Blake.
Belatedly, the assistant referee raises his flag for offside on Larin's initial run.

9 mins: Canada 0-0 Jamaica, 2-1 aggregate

What a save from Andre Blake. Keeps Jamaica in touch in the tie.
</item 150>

<item 151>
Jamaica vs Canada live score, result, updates, highlights from CONCACAF Nations League quarterfinal first leg (Sporting News, 2023-11-17T21:48:03+00:00)
They tried to wait it out tonight, but it just wasn't to be.

When Canada Soccer make the decision official, we will pass that information along as well as any contingency plan made public as well for if the pitch remains
unplayable at the new time.

Jamaica vs. Canada has been rescheduled to 10.30 AM ET tomorrow.#CanMNT — Oliver Platt (@plattoli) November 18, 2023

50 mins to potential kickoff: No word on tonight's match inside an hour until the possible kick time is not good news, as further delay could mean the
federation's officials are hashing out alternate plans.

It sounds like a decision will be made soon on whether tonight's match can go ahead. If it is necessary to push the game back, they would likely try to play
tomorrow, but if the pitch is still unplayable at that point, then further action would need to be taken.
</item 151>

<item 152>
Watch Argentina vs Paraguay live stream, TV channel, lineups, betting odds for World Cup qualifying match (Sporting News, 2023-10-12T21:11:00+00:00)
local time in Buenos Aires.

Here's how that time translates across some of the major territories:

Date Kickoff time USA/Canada Thu, Oct. 12 7 p.m. ET USA/Canada Thu, Oct. 12 4 p.m. PT UK Fri, Oct. 13 12 a.m. BST Australia Fri, Oct. 13 9 a.m. AEST India Fri,
Oct. 13 4:30 a.m. IST Hong Kong Fri, Oct. 13 7 a.m. HKT Malaysia Fri, Oct. 13 7 a.m. MYT Singapore Fri, Oct. 13 7 a.m. SGT New Zealand Fri, Oct. 13 11 a.m.
</item 152>

<item 153>
‘It happens’: All Blacks defend star centre after spray as Cheika heaps pressure on ‘favourites’ New Zealand (The Roar | Sports Writers Blog,
2023-10-18T20:55:55+00:00)
The All Blacks are 18-point favourites for the opening semi-final.

It comes despite Argentina knocking over the All Blacks last year in Christchurch, as well as a maiden defeat in 2020 in Sydney.

“The past sets us up beautifully for both teams,” Foster said.

“We do know each other but we don’t know each other terms of a Rugby World Cup, so at this stage in the tournament it’s new territory for us and as we’ve seen
World Cups are very different.”

“We have learnt to greatly respect Argentina. They have a rich history of overachieving at the World Cup and have done a fantastic job to get here at the same
level we are, so it is going to be a heck of a game.”

Advertisement

Foster said the All Blacks, who suffered a shock semi-final loss to Eddie Jones’ England in 2019, never consider themselves favourites.

“Firstly, you’ve never heard us say we’re favourites,” he said.
</item 153>

<item 154>
Argentina vs Paraguay live score, result, updates, highlights from CONMEBOL World Cup qualifying (Sporting News, 2023-10-12T23:22:00+00:00)
Yet in the end, Emiliano Martinez had himself another clean sheet as Paraguay failed to produce more than a single quality attacking chance.

The shutout gave Dibu an Argentine national team record, passing 609 minutes without conceding a goal, as Argentina have not been breached since Kylian Mbappe's
dramatic 118th minute equalizer in the 2022 World Cup final. Additionally, Lionel Scaloni has still never been beaten in World Cup qualifying as Argentina head
coach.

The Sporting News followed the Argentina vs. Paraguay match live, providing score updates, commentary and highlights as they happened.

MORE: Where to watch Argentina vs. Paraguay in World Cup qualifying

Argentina vs Paraguay final score

Score Goal scorers Argentina 1 Otamendi (4') Paraguay 0 —

Kickoff: 8 p.m. local (7 p.m. ET / 4 p.m.
</item 154>

<item 155>
Gio Reyna looks good in start for USMNT vs. Germany, but those involved in the finish are punished in 3-1 defeat (Sporting News, 2023-10-14T23:41:07+00:00)
are likely to play between now and the 2026 World Cup here in North America, and so it was viewed by coach Gregg Berhalter as a significant opportunity to learn
about his team. And what was learned, above all, was there needs to be an alternative approach to the midfield for whenever Tyler Adams is unavailable to play.

Adams is the one proven defensive midfielder — a No. 6, as they call it in soccer jargon — on the USMNT roster. He has been absent from the national team since
injuring his hamstring in the spring, and it’s possible now he’ll need a second surgery to address the issue.

The decision about how to replace him in the lineup was rather simple. It always was the plan for Reyna to play roughly half this game, and the obvious choice
in that circumstance, given the sometimes ridiculous controversy that developed from Reyna’s reserve role at the World Cup, was to have him start.
</item 155>

<item 156>
Jamaica vs Canada live score, result, updates, highlights from CONCACAF Nations League quarterfinal first leg (Sporting News, 2023-11-17T21:48:03+00:00)
“I will commit to being the catalyst that will set the tone for our group for every game, to help restore our club to where it deserves to be, I am confident of
that. We will be back and better.”#NERevs pic.twitter.com/A0mVyGdaAZ — Seth (@SethMan31) November 10, 2023

Jamaica vs Canada lineups & team news

Jamaica manager Hallgrimsson also described his side as being on a mission, but they faced it without New York Red Bulls forward Cory Burke because of a groin
problem.

Karoy Anderson, who plays for English club Charlton Athletic, was called up for the first time. "I was just shocked," the midfielder told the Addicks' website.
"I was looking at it for a long time just taking it in and I told my mum and she started crying."
</item 156>

<item 157>
Canada vs Jamaica live score, updates, highlights, result from CONCACAF Nations League quarterfinal second leg (Sporting News, 2023-11-21T22:35:30+00:00)
A second goal from Canada would end this tie. Davies threatens down the left once again but is flagged for offside.

37 mins: Canada 1-0 Jamaica, 3-1 aggregate

Eustaquiao swings the free kick into the back post and Miller just can't get his head to it. That was nearly a perfect delivery. It feels like a second goal is
coming.

35 mins: Canada 1-0 Jamaica, 3-1 aggregate

Canada look dangerous on the break. Davies breaks down the left. He drills a low ball through the penalty box but it deflects off a defender's legs and bounces
to safety. Jamaica have to be wary or this match will be over shortly.

31 mins: Canada 1-0 Jamaica, 3-1 aggregate

Gray plays the ball across the six-yard box, Bailey stabs the ball on goal but it's straight into the arms of Borjan.
</item 157>

<item 158>
Argentina vs Paraguay live score, result, updates, highlights from CONMEBOL World Cup qualifying (Sporting News, 2023-10-12T23:22:00+00:00)
Messi missed the last match against Bolivia, and missed four Inter Miami games after, but he returned for a half-hour of action in their final fixture before
the international break. However, he doesn't start, but is reportedly fit enough to come off the bench for most or all of the second half.

Nicolas Tagliafico started both matches in September, and while Marcos Acuna is back with the team following an injury, the former retains his starting spot.
Messi's club teammate Facundo Farias was also included on the roster but it'd be surprising if he saw the field.

Argentina starting lineup (4-3-3): E. Martinez (GK) — Molina, Romero, Otamendi, Tagliafico — De Paul, Mac Allister, E. Fernandez — J. Alvarez, L. Martinez, N.
Gonzalez.
</item 158>

<item 159>
The story behind anguished Wallabies star's photo (Wide World Of Sports, 2023-10-07T22:10:40+00:00)
"Last week 45,000 fans (versus Portugal), last night (60,000 in Lyon). Rugby's such a small aspect in terms of Australians but our fans have turned up here,
we've seen them and spoken to them and their unconditional love for us, the fact that they came 20,000km to get here and support us, has been awesome.

"My message is just to understand that we're working extremely hard, there's no stone unturned, especially the youth in this team, to leave the jersey in a
better place and just to stick with us.

"I know the results haven't been coming our way the last couple of years but when it does turn, that's what we're building towards.﻿"
</item 159>

<item 160>
NBL Round 4: Creek pours in points as Phoenix swamp Sixers, CJ claims Kings didn’t look after DJ (The Roar | Sports Writers Blog, 2023-10-19T21:03:08+00:00)
“When you’re missing a ton of shots you’ve got to win the offensive rebounding battle and they beat us on that.”

Tasmania burst out to a double-figure lead when they piled on 36 points during the opening period, and the margin blew out to 18 before halftime.

Doyle (12 points), Deng and Jack McVeigh (both 10) all did plenty of damage on the scoreboard in the first half for the visitors, who never trailed. Galloway’s
huge dunk sparked Sydney early in the third period and they cut the margin to three.

Advertisement

But he and Bolden soon exited and Crawford’s scintillating run gave the JackJumpers the upper hand. The Kings are hopeful Galloway will be fit for Saturday’s
trip to take on the Cairns Taipans.

“The doctors may have other plans, but he’s doing alright,” Abdelfattah said.
</item 160>

<item 161>
Canada vs Jamaica live score, updates, highlights, result from CONCACAF Nations League quarterfinal second leg (Sporting News, 2023-11-21T22:35:30+00:00)
Jamaica match live, providing score updates, commentary and highlights as they happened.

Canada vs. Jamaica result (full-time)

Score Aggregate Goal scorers Canada 2 4 Alphonso Davies (25)

Ismael Kone (69) Jamaica 3 4 Shamar Nicholson (63), (66)

Bobby De Cordova-Reid (78)

Kickoff: 7:30 p.m. local (7:30 p.m ET / 4:30 p.m.
</item 161>

<item 162>
Manchester United face Galatasaray with high hopes but bad memories (The Guardian, 2023-11-27T22:30:42+00:00)
skip past newsletter promotion Sign up to Football Daily Free daily newsletter Kick off your evenings with the Guardian's take on the world of football Privacy
Notice: Newsletters may contain info about charities, online ads, and content funded by outside parties. For more information see our Newsletters may contain
info about charities, online ads, and content funded by outside parties. For more information see our Privacy Policy . We use Google reCaptcha to protect our
website and the Google Privacy Policy and Terms of Service apply. after newsletter promotion

“I think that it is important sometimes that you have to go through those moments to realise what it takes. There are elements that happen in a football match
and elements that happen in the buildup to a football match, so you have to experience all those things if you want to be successful.”

The win against Everton on Sunday was defined by two teenagers, Alejandro Garnacho and Kobbie Mainoo.
</item 162>

<item 163>
What USMNT can expect from Julian Nagelsmann, Germany in first match for new manager (Sporting News, 2023-10-06T20:56:33+00:00)
"I would have tried to create a good atmosphere in Germany before the Euros. That's why I would be in all 10 European Championship stadiums for the friendly
matches and would have shown myself there once as a DFB selection. That can create a mood. But what do we want in the US at this point?"
</item 163>

<item 164>
‘It happens’: All Blacks defend star centre after spray as Cheika heaps pressure on ‘favourites’ New Zealand (The Roar | Sports Writers Blog,
2023-10-18T20:55:55+00:00)
PARIS – The All Blacks have downplayed Rieko Ioane’s gestures towards Ireland fans and retiring great Johnny Sexton, as the three-time world champions said they
have learned to “respect Argentina” ahead of their semi-final on Saturday (6am AEDT).

It comes as Michael Cheika embraced the underdog status and said he was hoping Los Pumas “inspired” Argentina “not by our results but by our ambition”, as the
former Wallabies coach readies for another clash against the All Blacks and a second semi-final.

Facebook Twitter Whatsapp Reddit Email Share

Ioane copped a spray from Sexton following their 28-24 nail-biting win over Ireland.

It came after the lethal back cupped his ear at Irish supporters at the Stade de France after the final whistle, as well as putting his finger to his lips in a
‘shush gesture’.
</item 164>

<item 165>
Manchester divided as ten Hag pressure mounts after United Hammered, Ange-ball pays off again as Spurs sink Everton (The Roar | Sports Writers Blog,
2023-12-23T21:19:19+00:00)
Klopp said Tsimikas’ collarbone was “definitely broken”, adding he will be “out for a long time.”

Andros Townsend headed the winner for Luton Town as they beat Newcastle United in their first match since captain Tom Lockyer suffered a cardiac arrest agasint
Bournemouth a week earlier.

Advertisement

PURE ANGE-BALL! Richarlison scores against his old club to give Tottenham the lead! ????



"What a superb goal from Spurs – they just passed their way through Everton!" ????



Stream #PLGoalRush LIVE, or on-demand after, here ????
</item 165>

<item 166>
‘Bleeds green and gold’: Ballsy career-saving call that’s delivered Arnie a record-breaking moment (The Roar | Sports Writers Blog, 2023-11-13T23:01:20+00:00)
“I was able to put lessons from that time into practice, develop and eventually return to the Socceroos much more prepared for the role. It’s been a privilege
to be part of the national team again with the benefit of that experience, and I’m immensely proud of what this group has been able to achieve in the last four
years.

“In my opinion, there’s no greater honour than representing your nation on the international stage. I look at the young players coming through the Socceroos
system now full of pride in the work they’ve put in to get where they are, and the journey that’s ahead of them.

“I’ve always loved being a part of the Socceroos culture and my desire to see Australia fulfil its footballing potential is still driving me to take this group
to further success.”

Australia starts the road to north America in Melbourne at AAMI Park on Thursday night, before travelling to the Middle East to play Palestine next Wednesday
(1.00am AEDT).
</item 166>

<item 167>
The story behind anguished Wallabies star's photo (Wide World Of Sports, 2023-10-07T22:10:40+00:00)
NEW PODCAST! Michael Atkinson and Sam Worthington preview a thrilling final round of pool games to decide the quarter-finalists at the Rugby World Cup in
France﻿

He wanted to regain form at club level ﻿with Urayasu D-Rocks but his hand remained up for Test selection.

"I chose to leave Australian shores and understand the ruling around that and what it holds," he said.

"I've got to perform for my club first and if you get the call up, you get the call up. If you don't, I'll take my three months break and enjoy that."

Kerevi is an unabashed Jones fan.

Eddie Jones with fans during a Wallabies training session at Stade Roger Baudras. (Getty)

"He's up at 4am working hard. We catch him in the gym, he's working hard and I swear he doesn't even sleep.
</item 167>

<item 168>
Ange aghast as Spurs suffer ‘unbelievable’ West Ham turnaround – with two of the worst goals you’ll see (The Roar | Sports Writers Blog,
2023-12-07T22:28:31+00:00)
Spursy. pic.twitter.com/DW6mgUVXnW — OptaJoe (@OptaJoe) December 7, 2023

West Ham aren’t far behind, with this result lifting them to ninth, just three points back from Spurs.

“Huge performance because of the quality of the opposition,” said coach David Moyes.

“We were up against it tonight. We had to dig in. Thankfully we just about scraped it.

“The quality Tottenham showed in the first half, I don’t know if we touched the ball for eight or nine minutes.

Advertisement

“We gained a bit of confidence once we got some passes. We wanted to get after them a bit more but by the same breath we were cautious about them picking us
off.

“We are a team who can give some of the good teams a bloody nose, we have that in us.”

Dwight McNeil fires Everton into the lead against Newcastle!
</item 168>

<item 169>
USA squad for October friendlies 2023: USMNT roster for friendly matches vs Germany, Ghana (Sporting News, 2023-10-04T22:42:00+00:00)
Also missing is Antonee Robinson, who Gregg Berhalter said is dealing with a sports hernia, and while he played through it last camp and recently for his club,
it's affecting him and therefore rest is the best option here.

Johnny Cardoso had to pull out of the September camp due to an ankle injury, but he has returned to action with Brazilian club Internacional, indicating a
return to fitness, and has been included on the squad.

With Adams injured, there has been some noise on social media calling for Heidenheim midfielder Lennard Maloney to be brought into the squad in October, and he
was given the call-up here. The 23-year-old was born in Berlin to an American father, appearing for the U.S. at the U-20 level in the past and stating his
desire to reach the USMNT senior squad.

MORE: All players in U.S.
</item 169>

<item 170>
NBL Round 5: Harvey hits Hail Mary for Hawks to topple Taipans at the buzzer, Cheatham injured as Sixers upset Breakers (The Roar | Sports Writers Blog,
2023-10-26T21:11:37+00:00)
Sobey and Smith then knocked down shots as the Bullets lead ballooned to 20.

The Wildcats did make a charge with a Pinder-inspired 11-0 run in the fourth to cut the deficit to three, but the Bullets answered with strong inside finishes
from Harrison and Bannan to secure the win.

United flex muscles in road win over JackJumpers

Melbourne United have had to withstand a hot start and finish from the Tasmania JackJumpers but in between were outstanding on the way to a 90-82 victory in the
NBL.

Advertisement

The league’s top two teams locked horns at a sold out MyState Bank Arena on Friday night and it was the JackJumpers who raced out of the blocks with a 17-4
start, but United took control from there.
</item 170>

<item 171>
Inter Miami friendly matches for 2024 preseason: Lionel Messi to play Newell's Old Boys, China tour cancelled (Sporting News, 2023-11-30T21:41:00+00:00)
According to Argentine journalist German Balcarce of River Plate publication RMG, the match will take place on January 20 and will be played at AT&T Stadium,
the home of the Dallas Cowboys. However, with the El Salvador friendly, which is confirmed by the club, happening literally the day before in El Salvador, it
would be impossible for Inter Miami to play this match as reported unless they split the squad.

The match would supposedly be the second leg of a two-part trip for River Plate, who will also meet Liga MX club Deportivo Guadalajara (formerly Chivas) on
January 17 at the same venue. This will be updated with any additional information on whether this match will be moved to another day or nixed entirely.
</item 171>

<item 172>
Jamaica vs Canada live score, result, updates, highlights from CONCACAF Nations League quarterfinal first leg (Sporting News, 2023-11-17T21:48:03+00:00)
The striker can only poke a low shot gently towards goalkeeper Andre Blake, who gathers.

7 mins: Jamaica 0-0 Canada

There isn't a great deal of action to report in the sunshine. Here's how Canada looked before kickoff.

4 mins: Jamaica 0-0 Canada

Jamaica should have scored! Leon Bailey is through on goal from a long ball but produces a tame, rushed finish that drops comfortably wide of Milan Borjan's
goal with the goalkeeper well off his line.

Manager Heimir Hallgrimsson turns and shows his frustration on the sideline, while Bailey - justifiably - looks sheepish. That was well short of the quality
he's capable of.

2 mins: Jamaica 0-0 Canada

Leon Bailey canters along the left flank and sends in a dangerous low cross which Canada do well to clear. Bailey is adjudged to have been offside.
</item 172>

<item 173>
Jamaica vs Canada live score, result, updates, highlights from CONCACAF Nations League quarterfinal first leg (Sporting News, 2023-11-17T21:48:03+00:00)
You will need a rowboat. 🚣 https://t.co/f66tH6lK3w pic.twitter.com/QvZZCIeI69 — Canada Soccer (@CanadaSoccerEN) November 17, 2023

1 hour 30 mins to kick: Copa America qualification is on the line for both these teams across the two quarterfinal legs. Advancement to the CONCACAF Nations
League semifinals is enough to book a place in next summer's competition.

The defeated team can, however, still qualify if they win their subsequent playoff matchup with another quarterfinal loser, which takes place in March. Still,
that's a tense and difficult prospect, and both sides will with to avoid that precarious situation, as missing out on the Copa America would be a monumental
disappointment for both Canada and Mexico.

HERE WE GO CANADA 🇨🇦⚔️
</item 173>

<item 174>
NBL Round 5: Harvey hits Hail Mary for Hawks to topple Taipans at the buzzer, Cheatham injured as Sixers upset Breakers (The Roar | Sports Writers Blog,
2023-10-26T21:11:37+00:00)
The guys are going in the right direction. “I’m not disappointed, I’m stoked.”

Bullets shoot down weakened Wildcats

Advertisement

The Brisbane Bullets have shrugged off the absence of two important players to outwork the Wildcats at their home RAC Arena in Perth and produce a performance
full of heart for their 84-79 NBL win.

Both teams were 2-4 coming into Friday’s match and on losing slides, but it was the Wildcats who had the pressure building, even with the Bullets being without
key pair, the suspended Aron Baynes and injured Shannon Scott.

Brisbane scored the first seven points before opening up a 20-point lead in the third quarter and going on to win by five after holding out against a furious
late charge from the home team.

The team effort of the Bullets was outstanding as they got another 17 points from captain Nathan Sobey.
</item 174>

<item 175>
European football: Eintracht Frankfurt hit Bayern for five in famous thrashing (The Guardian, 2023-12-09T20:46:25+00:00)
Eintracht put the ball in the net again, five minutes after the restart, to make it 4-1, outplaying Bayern with another textbook quick break and with Ebimbe
beating Manuel Neuer for his second goal of the afternoon. Ansgar Knauff then slotted in to make it 5-1 on the hour as Frankfurt became the first team in 48
years to score five goals in one hour against Bayern in the Bundesliga since their own 6-0 win in 1975.

Quick Guide How do I sign up for sport breaking news alerts? Show Download the Guardian app from the iOS App Store on iPhone or the Google Play store on Android
by searching for 'The Guardian'.

If you already have the Guardian app, make sure you’re on the most recent version.

In the Guardian app, tap the Menu button at the bottom right, then go to Settings (the gear icon), then Notifications.

Turn on sport notifications. Was this helpful? Thank you for your feedback.
</item 175>

<item 176>
What USMNT can expect from Julian Nagelsmann, Germany in first match for new manager (Sporting News, 2023-10-06T20:56:33+00:00)
14 MID Pascal Gross Brighton (ENG) 2 0 MID Ilkay Gundogan Barcelona (SPA) 69 17 MID Jonas Hoffman Bayer Leverkusen 22 4 MID Joshua Kimmich Bayern Munich 80 6
MID Jamal Musiala Bayern Munich 23 1 MID Leroy Sane Bayern Munich 55 13 MID Florian Wirtz Bayer Leverkusen 10 0 FWD Kevin Behrens Union Berlin 0 0 FWD Niklas
Fullkrug Borussia Dortmund 9 7 FWD Kai Havertz Arsenal (ENG) 39 13 FWD Thomas Muller Bayern Munich 123 45

Julian Nagelsmann tactics, style of play

Through his time at Bayern Munich, Julian Nagelsmann preferred a 4-2-3-1 formation with Joshua Kimmich and Leon Goretzka holding down the lynchpin central
midfield spots.
</item 176>

<item 177>
USA vs Germany player ratings: USMNT defensive errors blight positive performance by Pulisic, Weah (Sporting News, 2023-10-14T22:46:31+00:00)
RENTSCHLER FIELD, HARTFORD — The United States appeared well positioned to fight with a European power through 45 minutes, but the house of cards came crashing
down after the break as the U.S. men's national team succumbed to a 3-1 defeat to Germany in Hartford.

Presented with a chance to test themselves against a world-class opponent on home soil, the U.S. entered the break level as a Christian Pulisic stunner was
cancelled out by Ilkay Gundogan's poaching.

Yet after halftime, as Gio Reyna was withdrawn from his first start back under Gregg Berhalter to build his fitness, the U.S. midfield was overrun and the
defense committed a multitude of errors to allow the Germans to gain full control of proceedings.

"It’s frustrating because its just little moments," said U.S. goalkeeper Matt Turner after the match. "Little moments made a big difference at the World Cup,
and it’s kinda the same story here.”
</item 177>

<item 178>
Inter Miami friendly matches for 2024 preseason: Lionel Messi to play Newell's Old Boys, China tour cancelled (Sporting News, 2023-11-30T21:41:00+00:00)
With the 2023 MLS season closing earlier than expected for Inter Miami, eliminated from playoff contention, Lionel Messi will have significant time off before
the new campaign begins in February 2024.

With every new season come preseason friendlies, as the players hope to ramp up their match fitness prior to the start of the coming campaign. Players need game
time to build their bodies to the point where they can play full 90-minute matches, especially when they are contesting multiple games a week.

Inter Miami's preseason will be watched with extra observation as Messi draws considerable attention wherever he goes, home or abroad. The Argentina star had
looked like being part of a tour of China, although that's no longer the case, while the prospect of facing a familiar side from home is a tantalising one.

The Sporting News has compiled all the known preseason matches either confirmed or reported prior to the start of Inter Miami's 2024 season.
</item 178>

<item 179>
Jamaica vs Canada live score, result, updates, highlights from CONCACAF Nations League quarterfinal first leg (Sporting News, 2023-11-17T21:48:03+00:00)
Canada took a major step towards Copa America 2024 qualification as Stephen Eustaquio's 85th-minute strike gave them victory in their CONCACAF Nations League
quarterfinal first leg and a first win in Jamaica for 35 years.

Porto midfielder Eustaquio slotted in from Richie Laryea's surging run and low delivery, restoring the lead Canada had initially established through Jonathan
David during first-half added time.

Shamar Nicholson fired in Jamaica's equaliser 13 minutes after the break but their opponents will seal their place at Copa America if they avoid defeat in the
second leg at Ontario's BMO Field on Tuesday.
</item 179>

<item 180>
USA vs Germany player ratings: USMNT defensive errors blight positive performance by Pulisic, Weah (Sporting News, 2023-10-14T22:46:31+00:00)
The Celtic defender had 22 touches and gave away possession just two times, completing two dribbles and making two clearances. Carter-Vickers was not a target
for Germany to attack nearly as much as the other three defenders on the pitch, a strong nod to his abilities.

65th min: Brenden Aaronson — 7

Probably the the U.S. substitute to make the biggest impact, Brenden Aaronson was bright in the attack, dazzling with his dribbling skills and helping usher the
U.S. forward amidst a second-half onslaught from Germany. A good showing from the Union Berlin winger who needs confidence at the moment.

65th min: Ricardo Pepi — 5

It wasn't an ideal situation for Ricardo Pepi to enter in, coming on with the U.S. shell-shocked from the quickfire Germany double. Still, he provided very
little up front, with just eight touches in 24 minutes of action.
</item 180>

<item 181>
USA squad for October friendlies 2023: USMNT roster for friendly matches vs Germany, Ghana (Sporting News, 2023-10-04T22:42:00+00:00)
Cameron Carter-Vickers Celtic (SCO) 12 0 DEF Sergino Dest PSV Eindhoven (NED) 28 2 DEF DeJuan Jones New England Revolution (USA) 7 0 DEF Kristoffer Lund Palermo
(ITA) 2 0 DEF Kevin Paredes Wolfsburg (GER) 1 0 DEF Tim Ream Fulham (ENG) 52 1 DEF Chris Richards Crystal Palace (ENG) 12 1 DEF Miles Robinson Atlanta United
(USA) 27 3 DEF Joe Scally Gladbach (GER) 6 0 MID Johnny Cardoso Internacional (BRA) 7 0 MID Luca de la Torre Celta Vigo (SPA) 17 0 MID Lennard Maloney
Heidenheim (GER) 0 0 MID Weston McKennie Juventus (ITA) 46 11 MID Yunus Musah AC Milan (ITA) 29 0 MID Gio Reyna Borussia Dortmund (GER) 20 4 MID Malik Tillman
</item 181>

<item 182>
Jamaica vs Canada live score, result, updates, highlights from CONCACAF Nations League quarterfinal first leg (Sporting News, 2023-11-17T21:48:03+00:00)
Cheering scenes.

The official attendance is a little more than 3,500.

79 mins: Jamaica 1-1 Canada

Alphonso Davies shows some invention for Canada on the left, but the ball ends up in Andre Blake's arms.

76 mins: Jamaica 1-1 Canada

Leon Bailey is booked for an altercation with his marker. It's been a while since we've had a clear chance in this game – settle for a draw all-round?

73 mins: Jamaica 1-1 Canada

It's drinks break time. Canada emerged the stronger following the first-half drinks break...

70 mins: Jamaica 1-1 Canada

Canada have never lost at home to Jamaica, so you suspect they'll be satisfied with this result. Their opponents have shown enough to suggest they could spring
a surprise in the return game, though.

67 mins: Jamaica 1-1 Canada

A Canada substitution we could have mentioned...

SUBSTITUTION 🔁
</item 182>

<item 183>
USA squad for October friendlies 2023: USMNT roster for friendly matches vs Germany, Ghana (Sporting News, 2023-10-04T22:42:00+00:00)
0 MID Gio Reyna Borussia Dortmund (GER) 20 4 MID Malik Tillman PSV Eindhoven (NED) 6 0 FWD Brenden Aaronson Union Berlin (GER) 34 8 FWD Folarin Balogun Arsenal
(ENG) 4 2 FWD Ricardo Pepi PSV Eindhoven (NED) 18 9 FWD Christian Pulisic AC Milan (ITA) 62 26 FWD Tim Weah Juventus (ITA) 33 5 FWD Alex Zendejas Club America
(MEX) 7 1

Tyler Adams, Antonee Robinson injured for October camp

Gregg Berhalter largely has the entire first-choice player pool available for selection, with only a few injuries to work around.

There is one notable absence, as captain Tyler Adams remains sidelined with a frustrating long-term hamstring injury.
</item 183>

<item 184>
USA squad for October friendlies 2023: USMNT roster for friendly matches vs Germany, Ghana (Sporting News, 2023-10-04T22:42:00+00:00)
He was initially injured while playing for Leeds United back in March, and while he had finally recovered to make his Bournemouth debut in the EFL Cup in late
September, he played just 20 minutes off the bench before suffering a setback, sidelined again for the foreseeable future.

Gio Reyna has returned from his leg fracture and is called in for the first time under Berhalter since their falling out at the 2022 World Cup. Also included is
defender Cameron Carter-Vickers who only just made his debut for Celtic this season thanks to a hamstring injury. On the heels of that return just before the
international break, he is called in.

Goalkeepers Zack Steffen and Sean Johnson remain out of action due to injuries. Additionally, Josh Sargent is sidelined with a long-term ankle injury, while
Daryl Dike is also out after tearing his Achilles.
</item 184>

<item 185>
Jamaica vs Canada live score, result, updates, highlights from CONCACAF Nations League quarterfinal first leg (Sporting News, 2023-11-17T21:48:03+00:00)
ET. We continue to stand by for more official updates from Canada Soccer.

If played, the rain-soaked conditions could rival those of the match Canada played in Honduras in the summer of 2022, which was wet and wild.

50 mins 1 hour 50 mins to potential kick: ** Tonight's match will not kick off on time**

Our first true update from Canada Soccer concerning tonight's match states that kickoff has been pushed back at least an hour. The statement claims that the
match will not kickoff before 8 p.m. ET, language which seems to leave the possibility open for further postponements or even calling off the game. We will keep
you updated as we get more information.

UPDATE: Tonight's #CanMNT vs. Jamaica @CNationsLeague Match will not kickoff before 8PM ET due to "on-field issues"
</item 185>

<item 186>
Chicago Fire vs Inter Miami live score, result, updates, highlights from Lionel Messi in MLS match (Sporting News, 2023-10-04T23:33:00+00:00)
Frank Klopas withdraws Fabian Herbers and brings on an extra defender in Carlos Teran.

78th min: A crowd of 62,124 was announced for tonight's match, blowing out the old Chicago Fire record and setting a new club record at Soldier Field. They
didn't get to see Lionel Messi play, but they got to see their home team put on a rousing performance!

73rd min: GOAL! CHICAGO FIRE! Xherdan Shaqiri has his second as he skewers Inter Miami to put the match away! It's given away in midfield by Facundo Farias, and
Gaston Gimenez feeds Shaqiri through to begin the transitional play. Shaqiri, splitting two defenders, does it himself, cutting inside onto his left foot and
then burying the shot inside the near post past a helpless Drake Callender.

This one's over, and Inter Miami's playoff chances are on life support!

Shaqiri brace ✔️
</item 186>

<item 187>
What USMNT can expect from Julian Nagelsmann, Germany in first match for new manager (Sporting News, 2023-10-06T20:56:33+00:00)
Bayern Munich have their first game back against Mainz on Saturday, as does much of the Bundesliga.

"I don't know if I'd be interested in playing against Mexico in America before [the Euros hosted] in Germany," said Bayern Munich manager Thomas Tuchel prior to
the international break. "I don't know if anyone can explain this in a way that I can understand. I don't know who decided it, but it has been decided.

"There is a difference between a busy schedule and everything away from home and in different time zones. This is at the end of the endurance. No coach in the
world at this level will say otherwise."

"I don't understand the trip to the USA — for a variety of reasons," said former Germany international Lothar Matthaus to German outlet Bild back in the summer.
"I would have tried to create a good atmosphere in Germany before the Euros.
</item 187>

<item 188>
Jamaica vs Canada live score, result, updates, highlights from CONCACAF Nations League quarterfinal first leg (Sporting News, 2023-11-17T21:48:03+00:00)
It's possible for them to cancel the first leg and simply play the second leg in Canada, but the teams would have to agree to that. It would put Jamaica at a
serious disadvantage in a matchup with significant ramifications — Copa America qualification — on the line.

1 hour to potential kickoff: There is still no update on whether this game will take place tonight, or if so, what time. At least the players are keeping
themselves loose as they wait for the weather to lighten up!

Keeping warm in the hallway 👊 pic.twitter.com/COjBxNgQ8z — Canada Soccer (@CanadaSoccerEN) November 18, 2023

1 hour 15 mins to potential kick: Uh oh. More rain has struck in Kingston, leaving this match in even further limbo.

1 hour 30 mins to potential kick: No updates have been released since the previous delay. Lineups have yet to be announced with the viability of the match still
in flux.
</item 188>

<item 189>
Jamaica vs Canada live score, result, updates, highlights from CONCACAF Nations League quarterfinal first leg (Sporting News, 2023-11-17T21:48:03+00:00)
Andre Blake stands at his near post and directs some of his team-mates.

57 mins: Jamaica 1-1 Canada

Referee Mary Penso checked the pitchside monitor and agreed with Shamar Nicholson's protestations that the goal should have counted.

That goal came about because of a quick piece of thinking from Daniel Johnson, directing a freekick on to Shamar Nicholson's run while Canada appeared to have
switched off.

Watch:

It’s 1-1! Shamar Nicholson levels 🔥🇯🇲 pic.twitter.com/5CgCdKi6Lo — Concacaf Nations League (@CNationsLeague) November 18, 2023

56 mins: GOAL – Jamaica 1-1 Canada (Shamar Nicholson)

Jamaica have the ball in the net after Shamar Nicholson bursts onto a pass inside the penalty area and produces a cool, low finish!

The visiting bench celebrate but their exuberance is cooled by an offside flag going up.
</item 189>

<item 190>
USA vs Germany player ratings: USMNT defensive errors blight positive performance by Pulisic, Weah (Sporting News, 2023-10-14T22:46:31+00:00)
The Sporting News reviews how each USMNT player performed across the 90 minutes.

MORE: Recap the 3-1 defeat for the USMNT against Germany in Hartford

USA player ratings vs Germany

USA starting lineup (4-3-3, right to left): 1. Turner (GK) — 19. Scally, 4. Richards (Carter-Vickers, 66'), 13. Ream, 2. Dest — 7. Reyna (de la Torre, 46'), 6.
Musah, 8. McKennie (Cardoso, 75') — 21. Weah (Aaronson, 66'), 20. Balogun (Pepi, 66'), 10. Pulisic (Paredes, 75').
</item 190>

<item 191>
Jamaica vs Canada live score, result, updates, highlights from CONCACAF Nations League quarterfinal first leg (Sporting News, 2023-11-17T21:48:03+00:00)
Canada lineup (4-4-2, right to left): Borjan (GK) — Laryea, Vitoria, Miller, Adekugbe – Buchanan, Kone, Eustaquio, Davies – Larin, David

How to watch Jamaica vs Canada

Here's how to watch this CONCACAF Nations League match across selected areas of the world's major regions:

Region TV Streaming USA — Paramount+ Canada Fubo Canada, OneSoccer CONCACAF Go app UK — CONCACAF Go, YouTube Australia — CONCACAF Go, YouTube India — CONCACAF
Go, YouTube Hong Kong — CONCACAF Go, YouTube Malaysia — CONCACAF Go, YouTube Singapore — CONCACAF Go, YouTube New Zealand — CONCACAF Go, YouTube

USA: This game is available for streaming via Paramount+.

Canada: Fans in Canada can watch on Fubo Canada, OneSoccer and via CONCACAF's Go app and YouTube channel.
</item 191>

<item 192>
What USMNT can expect from Julian Nagelsmann, Germany in first match for new manager (Sporting News, 2023-10-06T20:56:33+00:00)
With the United States set to test themselves against one of Europe's most powerful sides, the opponents are entering a transitional phase as well.

Germany are considered one of the preeminent national team programs in the world, but recent years have humbled Die Mannschaft. They have been eliminated in the
group stage of two straight World Cup tournaments, an unthinkable slip in stature given they had never been bounced from any World Cup that early in history
prior to 2018.

With Hansi Flick unable to steer the team to safer waters in Qatar, Julian Nagelsmann has taken over as new Germany head coach.

At just 36 years old, Nagelsmann is a rising star, having spent three successful seasons at Hoffenheim followed by two years at RB Leipzig, which catapulted him
to the managerial post at Bayern Munich in 2021. He steered the Bavarian giants to the Bundesliga title in his first season, but he was sacked by the club in
March of 2023 amidst a furious league title fight.
</item 192>

<item 193>
Canada vs Jamaica live score, updates, highlights, result from CONCACAF Nations League quarterfinal second leg (Sporting News, 2023-11-21T22:35:30+00:00)
Canada vs Jamaica live stream, TV channel

TV channel Streaming Canada OneSoccer Fubo USA — Paramount+

English language broadcasts of the entire CONCACAF Nations League, with the exception of USMNT matches, can be found in the United States exclusively on CBS
streaming service Paramount+.

In Canada, the match can be found on OneSoccer, which is available to stream on Fubo.
</item 193>

<item 194>
USA vs Germany player ratings: USMNT defensive errors blight positive performance by Pulisic, Weah (Sporting News, 2023-10-14T22:46:31+00:00)
He featured his usual pressing, and came close to scoring once on a messy chance that Germany just barely managed to clear, but otherwise he didn't quite cause
the opposing back line problems to open spaces up for teammates.

75th min: Johnny Cardoso — 6

Johnny Cardoso only had 15 minutes at the end to showcase his abilities, but it begged the question why he or Lennard Maloney weren't the ones introduced at
halftime instead of Luca de la Torre. Cardoso lost possession just once in his 10 touches and completed a tackle, although he was also dribbled past a few times
as well.

75th min: Kevin Paredes — 5

With 10 touches in his 15 minutes of action towards the end of a mucked up game of numerous substitutions, Kevin Paredes didn't stand out, losing possession
four times and completing four passes. Tough to evaluate his time on the field, but he didn't stand out.
</item 194>

<item 195>
‘Bleeds green and gold’: Ballsy career-saving call that’s delivered Arnie a record-breaking moment (The Roar | Sports Writers Blog, 2023-11-13T23:01:20+00:00)
He got to answer critics like Mark Bosnich and Craig Foster as well – bluntly rejecting their negativity with the dismissive “who cares?”. That would have
tasted sweet.

On Tuesday, FA CEO James Johnson, who held firm on Arnold 20 months ago, got to congratulate the coach on his impending record-breaking match against Bangladesh
as 2026 World Cup qualifying starts on Thursday.

Advertisement

“Graham is one of the greatest contributors to the Socceroos,” Johnson said in a statement.

“He’s been a constant in the Australian football landscape for more than 30 years as both a player and coach, being a part of some of the Socceroos most
memorable moments.

“Anyone who knows Arnie will tell you he bleeds green and gold. His love for the Socceroos and football in Australia is both infectious and inspiring.
</item 195>

<item 196>
USA vs Germany player ratings: USMNT defensive errors blight positive performance by Pulisic, Weah (Sporting News, 2023-10-14T22:46:31+00:00)
If the U.S. had profited more from his attacking presence the narrative around his performance might be different, but with the story of the match focused on
the defensive errors, Dest is a guilty party.

CM: Yunus Musah — 6

Another player who did well in possession but struggled defensively, Yunus Musah dazzled at times on the ball but was beaten on the first Germany goal by
whiffing with his slide.

Musah's nutmeg of Florian Wirtz was a highlight moment of the match, and he was active on both ends of the pitch. Yet a few bad giveaways or defensive moments
betrayed his usual stoutness in the middle of the pitch. Overall, the mistakes didn't take away from his performance quite as much as Dest's, but they were
still concerning.

CM: Weston McKennie — 4

Other than a pair of critical blocks right before halftime, Weston McKennie was a mess through the first 45 minutes.
</item 196>

<item 197>
Wullaert Fires Belgium to 3-2 Home Win over England In UEFA Women’s Nations League (Sport Grill, 2023-10-31T21:42:17+00:00)
Belgium however were forced to defend for much of the last half-hour as Russo and Georgia Stanway saw shots denied, whilst substitute – Rachel Daly nodded wide
in the 80th minute from Walsh’s deep corner towards the left post.

Sarina Wiegman’s Lionesses were eventually made to pay for their wasted chances as Stanway handballed Daniels’ 83rd minute spot, which led referee – Esther
Staubli to award a penalty to the hosts.

Wullaert stepped up and fired the penalty into the bottom-left corner to put Belgium in front, despite Earps diving the correct way to try and make the save.

Belgium eventually clung on for victory which put them second in the group ahead of England and two points behind Netherlands, with their two rivals set to meet
on 1 December in a blockbuster showdown.

What’s Next?
</item 197>

<item 198>
Jamaica vs Canada live score, result, updates, highlights from CONCACAF Nations League quarterfinal first leg (Sporting News, 2023-11-17T21:48:03+00:00)
Update from Concacaf: KO time has been pushed back another hour. Will not kickoff before 9 pm ET tonight. https://t.co/YhPriTlvt7 — Canada Soccer
(@CanadaSoccerEN) November 18, 2023

1 hour to potential kickoff: There seems to be some positivity around this game taking place. The rain has tapered significantly, prompting some Jamaica fans to
take to their seats in celebration. Could we have a game tonight after all?

Despite it all, the vibes are still good here in Jamaica! 🤣 pic.twitter.com/z9uCZaKhFs — Canada Soccer (@CanadaSoccerEN) November 18, 2023

1 hour 30 minutes to potential kick: Some are speculating that, since the rain could taper off by 8 p.m. ET, that this match could indeed be played, just at a
significantly delayed kickoff time, such as 9 p.m. ET.
</item 198>

<item 199>
Ange aghast as Spurs suffer ‘unbelievable’ West Ham turnaround – with two of the worst goals you’ll see (The Roar | Sports Writers Blog,
2023-12-07T22:28:31+00:00)
Kieran Trippier makes the mistake and the Everton man makes him pay.



It’s a massive goal for the Toffees and Goodison Park goes wild.



LIVE | https://t.co/W8Ud2jDSwD#PL #OptusSport pic.twitter.com/RVSGfbKcKc — Optus Sport (@OptusSport) December 7, 2023

In the other match, Everton trounced Newcastle 3-0 to move clear of the relegation zone despite their ten point penalty for financial irregularities.

They left it late, with goals from Dwight McNeil, Abdoulaye Doucoure and Brazilian striker Beto enough to down the Magpies.

“Without those 10 points, we’d be in an amazing position,” said Toffees boss Sean Dyche. “20 points would be amazing relatively to the last two seasons here.

“We’ll see what the appeal brings.
</item 199>

<item 200>
USA vs Germany player ratings: USMNT defensive errors blight positive performance by Pulisic, Weah (Sporting News, 2023-10-14T22:46:31+00:00)
CM: Gio Reyna — 7

In his first 45 minutes of international football under Gregg Berhalter since the World Cup fallout, Gio Reyna was his usual self, drawing the attention of
German defenders and proving visionary with his passing. He combined with Folarin Balogun on a number of occasions on the counter, which is a link-up that U.S.
fans have been begging for more of.

Reyna was only fit for 45 minutes of play here as he returns from a leg injury, but it's no coincidence that Germany truly secured midfield dominance when he
came off the field. A promising performance for the young playmaker who should head back to Borussia Dortmund after this international break with plenty of
confidence moving forward.

RW: Tim Weah — 8

Though Germany carved the U.S. defense to pieces, their attacking threat remained strong, and almost all the danger came from the wings.
</item 200>
=== END ITEM id=e053e3d52d763c8a ===
