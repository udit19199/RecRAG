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

This file has 4 items.

=== ITEM id=43da417a9dc3e07b ===
Gold sentences and facts:
Sentence 0: This was the city of Chicago 's first professional sports championship since the Chicago Fire won MLS Cup ' 98 ( which came four months after the Chicago Bulls ' sixth NBA championship that year ) . The next major Chicago sports championship came in 2010 , when the NHL 's Chicago Blackhawks ended a 49 - year Stanley Cup title drought . With the Chicago Bears ' win in Super Bowl XX and the Chicago Cubs ' own World Series championship in 2016 , all Chicago sports teams have won at least one major championship since 1985 . Meanwhile , the Astros themselves made it back to the World Series in 2017 , but this time as an AL team , where they defeated the Los Angeles Dodgers in seven games , resulting in Houston 's first professional sports championship since the 2006 -- 07 Houston Dynamo won their back - to - back MLS Championships .
  Fact 0.0: The championship in this context was the first professional sports championship for the city of Chicago since the Chicago Fire won MLS Cup '98.
  Fact 0.1: The Chicago Fire won MLS Cup '98.
  Fact 0.2: The Chicago Fire's MLS Cup '98 win came four months after the Chicago Bulls' sixth NBA championship that year.
  Fact 0.3: The next major Chicago sports championship came in 2010.
  Fact 0.4: In 2010, the NHL's Chicago Blackhawks ended a 49-year Stanley Cup title drought.
  Fact 0.5: The Chicago Bears won Super Bowl XX.
  Fact 0.6: The Chicago Cubs won the World Series in 2016.
  Fact 0.7: All Chicago sports teams have won at least one major championship since 1985.
  Fact 0.8: The Astros made it back to the World Series in 2017.
  Fact 0.9: The Astros were in the 2017 World Series as an American League team.
  Fact 0.10: In 2017, the Astros defeated the Los Angeles Dodgers in seven games in the World Series.
  Fact 0.11: The Astros' 2017 World Series win resulted in Houston's first professional sports championship since the 2006-07 Houston Dynamo won their back-to-back MLS Championships.
  Fact 0.12: The Houston Dynamo won back-to-back MLS Championships in 2006-07.
Sentence 1: Neither team advanced to the post-season in 2006 , but the 2006 World Series again featured teams from the American League Central and National League Central divisions , this time represented by the Detroit Tigers and the St. Louis Cardinals , respectively . The Cardinals won the World Series in five games , in which manager Tony La Russa became the second manager to win the World Series in both American and National leagues , previously managing the Oakland Athletics to the 1989 World Series championship . Both the White Sox and the Astros were in the Wild Card race until the final weeks of the season , with the White Sox finishing with 90 wins , the Astros with 82 wins . The White Sox made their first post-2005 playoff appearance in 2008 , while the Astros would not return to the postseason until 2015 , their third season as an American League team and would not return to the World Series until 2017 , their fifth season as an American League team .
  Fact 1.0: Neither team advanced to the post-season in 2006.
  Fact 1.1: The 2006 World Series again featured teams from the American League Central and National League Central divisions.
  Fact 1.2: The Detroit Tigers and the St. Louis Cardinals represented the American League Central and the National League Central, respectively, in the 2006 World Series.
  Fact 1.3: The St. Louis Cardinals won the World Series in five games.
  Fact 1.4: In the 2006 World Series, manager Tony La Russa became the second manager to win the World Series in both the American and National leagues.
  Fact 1.5: Tony La Russa had previously managed the Oakland Athletics to the 1989 World Series championship.
  Fact 1.6: Both the White Sox and the Astros were in the Wild Card race until the final weeks of the season.
  Fact 1.7: The White Sox finished the season with 90 wins.
  Fact 1.8: The Astros finished the season with 82 wins.
  Fact 1.9: The White Sox made their first post-2005 playoff appearance in 2008.
  Fact 1.10: The Astros would not return to the postseason until 2015, their third season as an American League team.
  Fact 1.11: The Astros would not return to the World Series until 2017, their fifth season as an American League team.

Retrieved items:
<item 1>
Houston Astros
The contributions of the other starters -- Brandon Backe ( 10 -- 8 , 4.76 ) and rookie starters Ezequiel Astacio ( 3 -- 6 , 5.67 ) and Wandy Rodríguez ( 10 --
10 , 5.53 ) -- were less remarkable , but enough to push the Astros into position for a playoff run . The Astros won a wild card berth on the final day of the
regular season , becoming the first team since the world champion 1914 Boston Braves to qualify for the postseason after being 15 games under . 500 . The Astros
won the National League Division Series against the Atlanta Braves , 3 - 1 , with a game four that set postseason records for most innings ( 18 ) , most players
used by a single team ( 23 ) , and longest game time ( 5 hours and 50 minutes ) . Trailing by a score of 6 - 1 , Lance Berkman hit an eighth inning grand slam
to narrow the score to 6 -- 5 . In the bottom of the ninth , catcher Brad Ausmus , hit a game tying home run that allowed the game to continue in extra innings
.
</item 1>

<item 2>
2017 World Series
In the bottom of the inning , Yasiel Puig hit a home run off of Ken Giles and Enrique Hernández drove in Logan Forsythe to tie the game , with the latter being
the Dodgers ' first run that was not driven in by a home run . In the next inning , George Springer hit a two - run home run for the Astros off of Brandon
McCarthy to retake the lead . In the bottom of the 11th inning , Charlie Culberson homered off of Chris Devenski , who later struck out Puig to end the game .
This was the first ever World Series game in which a team hit home runs in the ninth , tenth and eleventh inning . The teams set a new record for combined home
runs in a single World Series game with eight and this was the first time in MLB history , regular season or postseason , that five home runs were hit in extra
innings . The Astros won their first World Series game in franchise history as they had been swept in their previous appearance in 2005 . Game 3 ( edit ) Lance
McCullers Jr. earned the win in Game 3 .
</item 2>

<item 3>
2005 World Series
The Astros were attempting to become the fourth consecutive wild card team to win the Series , following the Anaheim Angels ( 2002 ) , Florida Marlins ( 2003 )
and Boston Red Sox ( 2004 ) . Both teams were attempting to overcome decades of disappointment , with a combined 132 years between the two teams without a title
. The Astros were making their first Series appearance in 44 years of play , while the White Sox had waited exactly twice as long for a title , having last won
the Series in 1917 , and had not been in the Series since 1959 , three years before the Astros ' inaugural season . Like the 1982 World Series between the St.
Louis Cardinals and the Milwaukee Brewers , the 2005 World Series is one of only two World Series in the modern era ( 1903 -- present ) with no possibility for
a rematch between the two opponents , because the Astros moved to the American League in 2013 . However , the Brewers did meet the Cardinals in the 2011
National League Championship Series .
</item 3>

<item 4>
Houston Astros
-- 2014 ) Tom Lawless ( 2014 ) A.J. Hinch ( 2015 -- ) Houston Astros retired numbers 5 Jeff Bagwell 7 Craig Biggio 24 Jimmy Wynn 25 José Cruz 32 Jim Umbricht 33
Mike Scott 34 Nolan Ryan 40 Don Wilson 49 Larry Dierker Houston Astros 2017 World Series champions 1 Carlos Correa 2 Alex Bregman 3 Cameron Maybin 4 George
Springer ( World Series MVP ) 9 Marwin González 10 Yuli Gurriel 11 Evan Gattis 15 Carlos Beltrán 16 Brian McCann 21 Derek Fisher 22 Josh Reddick 27 José Altuve
( AL MVP ) 30 Juan Centeno 31 Collin McHugh 35 Justin Verlander ( ALCS MVP ) 36 Will Harris 41 Brad Peacock 43 Lance McCullers Jr . 44 Luke Gregerson 46
Francisco Liriano 47 Chris Devenski 50 Charlie Morton 53 Ken Giles 59 Joe Musgrove 60 Dallas Keuchel Manager 14 A.J.
</item 4>

<item 5>
2017 World Series
The 113th edition of the World Series , it was played between October 24 and November 1 . The series was a best - of - seven playoff between the National League
( NL ) champion Los Angeles Dodgers and the American League ( AL ) champion Houston Astros . It was sponsored by the internet television service YouTube TV and
officially known as the World Series presented by YouTube TV . The Astros defeated the Dodgers , four games to three , to win their first World Series in
franchise history , and the first team from Texas to do so . Both teams set a World Series record with a combined total of 25 home runs throughout the entire
series , including a team record 15 home runs by the Astros , and hit a combined total of eight home runs in Game 2 to set the single game World Series mark .
Houston outfielder George Springer was named as the World Series Most Valuable Player ( MVP ) after hitting five home runs in the series to tie a World Series
record with Reggie Jackson in 1977 and Dodgers ' 2017 World Series representative Chase Utley in 2009 when he played for the Philadelphia Phillies .
</item 5>

<item 6>
Houston Astros
Louis , but would win the next three games , with Roy Oswalt getting the win . Though the Astros were poised to close out the series in Game Five in Houston ,
Brad Lidge gave up a monstrous two - out three - run home run to Albert Pujols , forcing the series to a sixth game in St. Louis , where the Astros clinched a
World Series appearance . Roy Oswalt was named NLCS MVP , having gone 2 -- 0 with a 1.29 ERA in the series . Current honorary NL President William Y. Giles
presented the league champion Astros with the Warren C. Giles Trophy . Warren Giles , William 's father and President of the National League from 1951 to 1969 ,
had awarded an MLB franchise to the city of Houston in 1960 . The Astros faced the Chicago White Sox in the World Series . Chicago had been considered the
slight favorite but would win all four games , the first two at U.S. Cellular Field in Chicago and the final two in Houston .
</item 6>

<item 7>
2017 World Series
Seattle Texas NL East Atlanta Miami NY Mets Philadelphia Washington NL Central Chi Cubs Cincinnati Milwaukee Pittsburgh St. Louis NL West Arizona Colorado LA
Dodgers San Diego San Francisco 2017 MLB draft 2017 All - Star Game 2017 MLB Little League Classic Players Weekend 2017 World Series Houston Astros 2017 World
Series champions 1 Carlos Correa 2 Alex Bregman 3 Cameron Maybin 4 George Springer ( World Series MVP ) 9 Marwin González 10 Yuli Gurriel 11 Evan Gattis 15
Carlos Beltrán 16 Brian McCann 21 Derek Fisher 22 Josh Reddick 27 José Altuve ( AL MVP ) 30 Juan Centeno 31 Collin McHugh 35 Justin Verlander ( ALCS MVP ) 36
Will Harris 41 Brad Peacock 43 Lance McCullers Jr . 44 Luke Gregerson 46 Francisco Liriano 47 Chris Devenski 50 Charlie Morton 53 Ken Giles 59 Joe Musgrove 60
Dallas Keuchel Manager 14 A.J.
</item 7>

<item 8>
Houston Astros
Cellular Field in Chicago and the final two in Houston . Game 3 marked the first World Series game held in the state of Texas , and was the longest game in
World Series history , lasting 5 hours and 41 minutes . This World Series was marked by a controversy involving the Minute Maid Park roof . MLB & Commissioner
Bud Selig insisted that the Astros must play with the roof open which mitigated the intensity and enthusiasm of the cheering Astros fans . 2006 -- 2010 : the
decline ( edit ) In the 2006 offseason , the team signed Preston Wilson and moved Berkman to first base , ending the long tenure of Jeff Bagwell . The Astros
renewed the contract with Clemens and traded two minor league prospects to the Tampa Bay Devil Rays for left - handed hitter Aubrey Huff . By August , Preston
Wilson complained about his playing time after the return of Luke Scott from AAA Round Rock . The Astros released Wilson and he was signed by St. Louis . A
dramatic season end included wins in 10 of their last 12 games , but the Astros missed a playoff appearance when they lost the final game of the season to the
Atlanta Braves .
</item 8>

<item 9>
2005 World Series
With the Astros on the verge of clinching their first ever National League pennant in Game 5 , Albert Pujols hit a mammoth three - run home run off Brad Lidge
in the top of the ninth inning to take the lead , and subsequently stave off elimination . However , behind NLCS MVP Roy Oswalt , the Astros were able to defeat
the Cards 5 -- 1 in Game 6 and earned a trip to the World Series . This was the Astros ' first World Series appearance in franchise history . Matchups ( edit )
Game 1 ( edit ) Saturday , October 22 , 2005 7 : 05 pm ( CDT ) at U.S.
</item 9>

<item 10>
2017 World Series
2017 World Series - wikipedia 2017 World Series Jump to : navigation , search 2017 World Series Team ( Wins ) Manager ( s ) Season Houston Astros ( 4 ) A.J.
Hinch 101 -- 61 (. 623 ) Los Angeles Dodgers ( 3 ) Dave Roberts 104 -- 58 (. 642 ) Dates October 24 -- November 1 MVP George Springer ( Houston ) Umpires Phil
Cuzzi ( Games 1 -- 2 ) , Gerry Davis ( crew chief ) , Laz Díaz , Dan Iassogna , Bill Miller , Paul Nauert , Mark Wegner ( Games 3 -- 7 ) ALCS Houston Astros
defeated New York Yankees , 4 -- 3 NLCS Los Angeles Dodgers defeated Chicago Cubs , 4 -- 1 Broadcast Television Fox Fox Deportes MLB International TV announcers
Joe Buck , John Smoltz , Ken Rosenthal , and Tom Verducci ( Fox ) Rolando Nichols , Carlos Álvarez , Edgar Gonzalez ,
</item 10>

<item 11>
2005 World Series
2016 2017 2018 Houston Astros Formerly the Houston Colt . 45s Based in Houston , Texas Franchise Expansion Draft History Seasons Records No - hitters Awards
Players Managers Owners and executives First - round draft picks Opening Day starting pitchers All articles Ballparks Colt Stadium Houston Astrodome Minute Maid
Park Spring training : Geronimo Park Cocoa Expo Stadium Osceola County Stadium The Ballpark of the Palm Beaches Lore 1980 NL West tie - breaker game Killer B 's
2015 AL Wild Card Game Houston Strong Culture AstroTurf Orbit Crawford Boxes Tal 's Hill Continental League Houston Buffs Houston College Classic Ball Four (
Jim Bouton book ) The Bad News Bears in Breaking Training Murder at the World Series Night Game `` The Hot Tub '' ( Seinfeld episode ) Boyhood `` Holy Toledo !
'' Sunshine Kids Darryl Kile Award Key personnel Owner : Jim Crane President : Reid Ryan General Manager : Jeff Luhnow Manager : A.J.
</item 11>

<item 12>
2017 World Series
October 25 , 2017 , 5 : 17 pm ( PDT ) at Dodger Stadium in Los Angeles , California , 93 ° F ( 34 ° C ) , clear Team 5 6 7 8 9 10 11 Houston 0 0 0 0 0 0 7 14
Los Angeles 0 0 0 0 0 0 0 6 5 0 WP : Chris Devenski ( 1 -- 0 ) LP : Brandon McCarthy ( 0 -- 1 ) Home runs : HOU : Marwin González ( 1 ) , José Altuve ( 1 ) ,
Carlos Correa ( 1 ) , George Springer ( 1 ) LAD : Joc Pederson ( 1 ) , Corey Seager ( 1 ) , Yasiel Puig ( 1 ) , Charlie Culberson ( 1 ) Attendance : 54,293 The
starting pitchers for Game 2 were Rich Hill for the Dodgers and Justin Verlander for the Astros . The Astros scored first when Bregman drove in Josh Reddick
with a hit in the third inning .
</item 12>

<item 13>
2017 World Series
In the bottom of the seventh inning , Springer hit a home run off the first pitch he saw off of Morrow , who was pitching for the third consecutive day , to tie
the game . Bregman scored on a double by Altuve to put the Astros ahead for the first time in the game , and then Correa hit a two - run home run to extend the
lead . Seager doubled in a run in the top of the eighth inning , but McCann hit a home run in the bottom of the inning . That was the 21st home run of the
series , tying the record set in the 2002 World Series . Puig broke the record with a two - run home run in the top of the ninth inning . Down to their last
strike , Chris Taylor drove in Barnes to tie the game with a single . In the tenth inning , Jansen hit McCann with a pitch to put him on base with two outs .
Subsequently , Springer walked on five pitches to move McCann to second base . McCann was then replaced by pinch runner Derek Fisher . On the next pitch ,
Bregman singled in Fisher for the winning run .
</item 13>

<item 14>
2017 World Series
Houston Astros ( edit ) Main article : 2017 Houston Astros season The Astros wore a patch during the 2017 World Series in support of Hurricane Harvey victims in
Houston With a 101 -- 61 regular season record , the team won its first American League West title since moving from the National League Central starting in its
2013 season , and their first division title since 2001 . In the American League Division Series , they defeated the Boston Red Sox in four games and then
defeated the New York Yankees in the American League Championship Series ( ALCS ) in seven games . This was their second World Series appearance and first since
2005 , when they were swept in four games by the Chicago White Sox . They became the first team in history to make it to the World Series as members of both the
National League and the American League . The city of Houston in August 2017 suffered record flooding from Hurricane Harvey . The team began to wear patches
which had the logo of the team with the word `` Strong '' on the bottom of the patch , as well as promoting the hashtag Houston Strong . Manager A.J.
</item 14>

<item 15>
2005 World Series
The Astros wasted a chance in the sixth , Jason Lane striking out with the bases loaded . The White Sox in the top of the seventh put runners at second and
third , but shortstop Juan Uribe struck out to end the inning . Chicago broke through in the next inning against embattled Houston closer Brad Lidge . Willie
Harris hit a pinch - hit single . Podsednik advanced him with a sacrifice bunt . Carl Everett pinch - hit for Iguchi and grounded out to the right side to allow
Harris to move to third . Jermaine Dye , the Most Valuable Player of the series , had the game - winning single , driving in Harris . Things got a little sticky
for the Sox in the Astros half of the eighth when reliever Cliff Politte hit Willy Taveras , threw a wild pitch , sending Taveras to second , and walked Lance
Berkman . After Morgan Ensberg flew out to center , the White Sox manager Ozzie Guillén brought in Neal Cotts to finish the inning . Cotts induced pinch -
hitter José Vizcaíno into a ground out to Uribe .
</item 15>

<item 16>
2005 World Series
Pierzynski hit a two - out double to Tal 's Hill , driving in two runs , scoring Iguchi and Dye giving the Sox the lead . The Astros rallied in the last of the
eighth with two outs when Lane 's double scored Ensberg with the tying run after back - to - back walks by Ensberg and Mike Lamb , giving Dustin Hermanson a
blown save . Houston tried to rally to win in the ninth , but stranded Chris Burke at third , after he had walked , reached second on an error and stolen third
. The Astros tried again in the 10th as well as in the 11th , but failed each time . In the top of the 14th , after the Sox hit into a spectacular double play
started by Ensberg , Geoff Blum ( a former Astro and the Astros ' television color analyst as of 2015 ) , who had entered the game in the 13th , homered to
right with two outs off Ezequiel Astacio . Infield singles by Rowand and Crede were followed by walks to Uribe and Chris Widger .
</item 16>

<item 17>
2017 World Series
Forsythe drove in Cody Bellinger to tie the game in the top of the seventh . Morton struck out seven and only allowed three hits and one run in 6 ​ ⁄ innings .
Bellinger then drove in the go - ahead run with a double in the top of the ninth off of Giles and the Dodgers added four more runs on a sacrifice fly by Austin
Barnes and a three - run homer by Pederson . Bregman homered off of Jansen in the bottom of the ninth but the Dodgers managed to even up the series . The Astros
had two hits in the game ; both were home runs . This was the first game in World Series history where both starting pitchers allowed four or fewer baserunners
. After Game 4 , both teams ' pitching coaches , Rick Honeycutt for the Dodgers and Brent Strom for the Astros , commented on how the baseball being used for
the World Series is slicker than the baseball used during the regular season . Pitchers on both teams noted that this difference has made it more difficult for
them to throw their sliders . Game 5 ( edit ) Alex Bregman drove in the game - winning run in Game 5 .
</item 17>

<item 18>
Houston Astros
They finished 101 -- 61 , with a 21 - game lead in the division , and faced the Red Sox in the first round of the AL playoffs . The Astros defeated the Red Sox
three games to one , and advanced to the American League Championship Series against the New York Yankees . The Astros won the ALCS four games to three , and
advanced to the World Series to play against the Los Angeles Dodgers . The Astros defeated the Dodgers in the deciding seventh game of the World Series ,
winning the first championship in franchise history . The city of Houston celebrated the team 's accomplishment with a parade on the afternoon of November 3 ,
2017 . Houston 's Independent School District gave the students and teachers the day off to watch the parade . On November 16 , 2017 Jose Altuve was named the
American League Most Valuable Player , capping off a historic season in which he accumulated 200 hits for the fourth consecutive season , led the majors with a
. 346 BA , and was the unquestioned clubhouse leader of the World Series Champions .
</item 18>

<item 19>
2017 World Series
Team 5 6 7 8 9 10 11 Houston Astros 7 5 34 56 Los Angeles Dodgers 0 9 8 34 47 Home runs : HOU : George Springer ( 5 ) , José Altuve ( 2 ) , Alex Bregman ( 2 ) ,
Carlos Correa ( 2 ) , Yuli Gurriel ( 2 ) , Marwin González ( 1 ) , Brian McCann ( 1 ) LAD : Joc Pederson ( 3 ) , Yasiel Puig ( 2 ) , Cody Bellinger ( 1 ) ,
Charlie Culberson ( 1 ) , Corey Seager ( 1 ) , Chris Taylor ( 1 ) , Justin Turner ( 1 ) Total attendance : 346,702 Average attendance : 49,529 Winning player 's
share : $438,901.57 . Losing player 's share : $259,722.14 .
</item 19>

<item 20>
2017 World Series
Morton pitched four innings of relief to earn the win , as Corey Seager grounded out to José Altuve , who threw to Yuli Gurriel to end the game , series ,
baseball season , with the Astros winning their first championship in franchise history , and ending their 56 - year drought . The Astros became the third
consecutive road team to win a World Series Game 7 as well as the fourth consecutive team to end a World Series on the road ( after the 2014 Giants , 2015
Royals and 2016 Cubs ) . They also became just the second team to win a seven game League Championship Series and a seven game World Series in the same year ,
following the 1985 Kansas City Royals . Springer won the World Series MVP Award . Composite line score ( edit ) 2017 World Series ( 4 -- 3 ) : Houston Astros
beat Los Angeles Dodgers .
</item 20>
=== END ITEM id=43da417a9dc3e07b ===

=== ITEM id=81f1b732f14898cd ===
Gold sentences and facts:
Sentence 0: Hou Hsiao-hsien (] born 8 April 1947) is a Taiwanese film director, screenwriter, producer and actor.
  Fact 0.0: Hou Hsiao-hsien was born on 8 April 1947.
  Fact 0.1: Hou Hsiao-hsien is a Taiwanese film director.
  Fact 0.2: Hou Hsiao-hsien is a Taiwanese screenwriter.
  Fact 0.3: Hou Hsiao-hsien is a Taiwanese producer.
  Fact 0.4: Hou Hsiao-hsien is a Taiwanese actor.
Sentence 1:  He is a leading figure in world cinema and in Taiwan's New Wave cinema movement, an auteur.
  Fact 1.0: Hou Hsiao-hsien is a leading figure in world cinema.
  Fact 1.1: Hou Hsiao-hsien is a leading figure in Taiwan's New Wave cinema movement.
  Fact 1.2: Hou Hsiao-hsien is an auteur.
Sentence 2:  He won the Golden Lion at the Venice Film Festival in 1989 for his film "A City of Sadness" (1989), and the Best Director award at the Cannes Film Festival in 2015 for "The Assassin" (2015).
  Fact 2.0: Hou Hsiao-hsien won the Golden Lion at the Venice Film Festival in 1989.
  Fact 2.1: Hou Hsiao-hsien won the Golden Lion for his film "A City of Sadness" (1989).
  Fact 2.2: Hou Hsiao-hsien won the Best Director award at the Cannes Film Festival in 2015.
  Fact 2.3: Hou Hsiao-hsien won the Best Director award at Cannes for his film "The Assassin" (2015).
Sentence 3:  Other highly regarded works of his include "The Puppetmaster" (1993) and "Flowers of Shanghai" (1998).
  Fact 3.0: "The Puppetmaster" (1993) is a highly regarded work by Hou Hsiao-hsien.
  Fact 3.1: "Flowers of Shanghai" (1998) is a highly regarded work by Hou Hsiao-hsien.
Sentence 4: Kenneth John "Kenny" Ortega (born April 18, 1950) is an American producer, director, and choreographer.
  Fact 4.0: Kenny Ortega (Kenneth John Ortega) was born on April 18, 1950.
  Fact 4.1: Kenny Ortega is an American producer.
  Fact 4.2: Kenny Ortega is an American director.
  Fact 4.3: Kenny Ortega is an American choreographer.
Sentence 5:  He is best known for directing "Hocus Pocus", the "High School Musical" trilogy, "Descendants" and Michael Jackson's "This Is It" concerts.
  Fact 5.0: Kenny Ortega is best known for directing "Hocus Pocus".
  Fact 5.1: Kenny Ortega is best known for directing the "High School Musical" trilogy.
  Fact 5.2: Kenny Ortega is best known for directing "Descendants".
  Fact 5.3: Kenny Ortega is best known for directing Michael Jackson's "This Is It" concerts.

Retrieved items:
<item 1>
The Private Eyes (1976 film)
The Private Eyes is a 1976 Hong Kong comedy film written, directed by and starring Michael Hui and co-starring his brothers, Samuel Hui and Ricky Hui, and also
starring Shih Kien and Richard Ng in his second film role.

 John Woo was the production designer and also co-director though he was uncredited.

 Sammo Hung served as the film's action director and Jackie Chan was also a stuntman.

 This is the third film of the Hui Brothers and it is the first film that established the Hui Brothers' comedies internationally.
</item 1>

<item 2>
Flight of the Red Balloon
Flight of the Red Balloon (French: Le voyage du ballon rouge ) is a 2007 French-Taiwanese film directed by Hou Hsiao-hsien.

 It is the first part in a new series of films produced by Musée d'Orsay, and tells the story of a French family as seen through the eyes of a Chinese student.

 The film was shot in August and September 2006 on location in Paris.

 This is Hou Hsiao-hsien's first non-Asian film.

 It references the classic 1956 French short "The Red Balloon" directed by Albert Lamorisse.
</item 2>

<item 3>
Academy Honorary Award
The Academy Honorary Award is often awarded in preference to those with noted achievements in motion pictures who have nevertheless never won an Academy Award.

 Thus, many of its recipients are Classic Hollywood stars, such as Lillian Gish, Barbara Stanwyck, Kirk Douglas, and Lauren Bacall.
</item 3>

<item 4>
Academy Award for Best Film Editing
This process is essentially the reverse of that of the British Academy of Film and Television Arts (BAFTA); nominations for the BAFTA Award for Best Editing are
done by a general ballot of Academy voters, and the winner is selected by members of the editing chapter.
</item 4>

<item 5>
Takeshi Fukunaga
Takeshi Fukunaga is a Japanese filmmaker based in New York.

 His first feature film, "Out of My Hand" (2015) premiered in the Panorama section at the 65th Berlin International Film Festival and won the Top Prize at the
2015 Los Angeles Film Festival.

 The film was later released worldwide through Ava DuVernay’s distribution company, ARRAY.

 Takeshi was nominated for the John Cassavetes Award at the 2016 Independent Spirit Awards.

 In 2017, he was selected for The Residence by Cannes Film Festival's Cinéfondation to develop his second feature film.
</item 5>

<item 6>
Holly Hunter
Holly Hunter (born March 20, 1958) is an American actress and producer.

 For her performance as Ada McGrath in the 1993 film "The Piano", she won the Academy Award for Best Actress, BAFTA Award for Best Actress in a Leading Role,
AACTA Award for Best Actress in a Leading Role, Golden Globe Award for Best Actress – Motion Picture Drama, and the Cannes Best Actress Award.

 She was also nominated for the Academy Award for Best Actress for "Broadcast News" (1987), and the Academy Award for Best Supporting Actress for "The Firm"
(1993) and "Thirteen" (2003).
</item 6>

<item 7>
Loveleen Tandan
Loveleen Tandan is an Indian film director and casting director.

 She is the "Co-Director: India" of the four time Golden Globe, seven time BAFTA Award and eight Academy Award winning (including best picture) "Slumdog
Millionaire" (2008), for which she shared a New York Film Critics Online Award, Rotterdam International Film Festival Award and Amanda Awards, Norway, of "Best
Director" with Danny Boyle.

 She has also been the Casting Director for several other films, including the Golden Lion winning and Golden Globe nominated "Monsoon Wedding" (2001) and the
BAFTA Award nominated "Brick Lane" (2007).

 She has been a Casting Consultant for the Gotham Award and Independent Spirit Award nominated film "The Namesake" (2007).
</item 7>

<item 8>
Cate Blanchett
Catherine Elise Blanchett, {'1': ", '2': ", '3': ", '4': "} ( ; born 14 May 1969) is an Australian actress and theatre director.

 She has received international acclaim and many accolades, including two Academy Awards, three Golden Globe Awards, three BAFTA Awards, six AACTA Awards, and
three Screen Actors Guild Awards. Blanchett came to international attention for her role as Elizabeth I of England in Shekhar Kapur's 1998 film "Elizabeth", for
which she won the BAFTA Award for Best Actress, the Golden Globe Award, and earned her first Academy Award for Best Actress nomination.

 Her portrayal of Katharine Hepburn in Martin Scorsese's 2004 film "The Aviator" brought her critical acclaim and many accolades, including the Academy Award
for Best Actress in a Supporting Role, making her the only actor to win an Oscar for portraying another Oscar-winning actor.

 In 2013, she starred as Jasmine Francis in Woody Allen's "Blue Jasmine", for which she won numerous accolades including the Academy Award for Best Actress.
</item 8>

<item 9>
Rick Carter
Rick Carter (born 1950) is an American production designer and art director.

 He is known for his work in the film "Forrest Gump", which earned him an Oscar nomination, as well as numerous nominations of other awards for his work in
"Amistad" and "A.I. Artificial Intelligence".

 Other films include "Cast Away", "War of the Worlds", "What Lies Beneath", "Jurassic Park", "Avatar", and "Back to the Future Part II" and "Part III".

 Many of the films that he has worked on are directed by Steven Spielberg or Robert Zemeckis.

 For his part in the Art Direction of "Avatar", he was awarded the Academy Award for Best Production Design alongside Robert Stromberg and Kim Sinclair.

 In 2013, Carter won his second Academy Award, for production design on Steven Spielberg's biopic, "Lincoln".
</item 9>

<item 10>
Danny Boyle
Danny Boyle (born 20 October 1956) is an English director, producer, screenwriter and theatre director, known for his work on films including "Shallow Grave",
"Trainspotting", "The Beach", "28 Days Later", "Sunshine", "Slumdog Millionaire", "127 Hours", and "Steve Jobs".

 His debut film "Shallow Grave" won the BAFTA Award for Best British Film.

 Boyle's 2008 film "Slumdog Millionaire" was nominated for ten Academy Awards and won eight, including the Academy Award for Best Director.

 He also won the Golden Globe and BAFTA Award for Best Director.

 Boyle was presented with the Extraordinary Contribution to Filmmaking Award at the 2008 Austin Film Festival, where he also introduced that year's AFF Audience
Award Winner "Slumdog Millionaire".
</item 10>

<item 11>
Academy Honorary Award
The Academy Honorary Award – instituted in 1948 for the 21st Academy Awards (previously called the Special Award, which was first presented in early 1929) – is
given annually by the Board of Governors of the Academy of Motion Picture Arts and Sciences (AMPAS) to celebrate motion picture achievements that are not
covered by existing Academy Awards, although prior winners of competitive Academy Awards are not excluded from receiving the Honorary Award.

 Unless otherwise specified, Honorary Award recipients receive the same gold Oscar statuettes received by winners of the competitive Academy Awards.

 Unlike the Special Achievement Award instituted in 1972 (and discontinued in 1995), those on whom the Academy confers its Honorary Award do not have to meet
"the Academy's eligibility year and deadline requirements."

 Like the Special Achievement Award, the Special Award and Honorary Award have been used to reward significant achievements of the year that did not fit in
existing categories, subsequently leading the Academy to establish several new categories, and to honor exceptional career achievements, contributions to the
motion picture industry, and service to the Academy.
</item 11>

<item 12>
The Assassin (2015 film)
The Assassin (; or: "The Assassin Niè Yǐnniáng") is a 2015 wuxia film directed by Taiwanese director Hou Hsiao-hsien.

 A Taiwan/China/Hong Kong co-production, it was an official selection in the main competition section at the 2015 Cannes Film Festival.

 At Cannes, Hou won the award for Best Director.

 It was released in China and Hong Kong on 27 August, and a day later in Taiwan on 28 August 2015.

 It was selected as the Taiwanese entry for the Best Foreign Language Film at the 88th Academy Awards but it was not nominated.
</item 12>

<item 13>
Hou Hsiao-hsien
Hou Hsiao-hsien (] born 8 April 1947) is a Taiwanese film director, screenwriter, producer and actor.

 He is a leading figure in world cinema and in Taiwan's New Wave cinema movement, an auteur.

 He won the Golden Lion at the Venice Film Festival in 1989 for his film "A City of Sadness" (1989), and the Best Director award at the Cannes Film Festival in
2015 for "The Assassin" (2015).

 Other highly regarded works of his include "The Puppetmaster" (1993) and "Flowers of Shanghai" (1998).
</item 13>

<item 14>
F. Keogh Gleason
Francis Keogh Gleason (April 14, 1906 – December 18, 1982) was a resident set decorator at MGM studios for over 40 years.

 In that time he won 4 Academy Awards (for "An American in Paris" in 1951, "The Bad and the Beautiful" in 1952, "Somebody Up There Likes Me" in 1956 and "Gigi"
in 1958) and was nominated an additional 3 times.

 Gleason graduated from the Minnesota School of Fine Arts (now known as the Minneapolis College of Art and Design) in 1927.
</item 14>

<item 15>
Academy Award for Best Film Editing
The Academy Award for Best Film Editing is one of the annual awards of the Academy of Motion Picture Arts and Sciences (AMPAS).

 Nominations for this award are closely correlated with the Academy Award for Best Picture.

 For 33 consecutive years, 1981 to 2013, every Best Picture winner had also been nominated for the Film Editing Oscar, and about two thirds of the Best Picture
winners have also won for Film Editing.

 Only the principal, "above the line" editor(s) as listed in the film's credits are named on the award; additional editors, supervising editors, etc. are not
currently eligible.

 The nominations for this Academy Award are determined by a ballot of the voting members of the Editing Branch of the Academy; there were 220 members of the
Editing Branch in 2012.

 The members may vote for up to five of the eligible films in the order of their preference; the five films with the largest vote totals are selected as
nominees.

 The Academy Award itself is selected from the nominated films by a subsequent ballot of all active and life members of the Academy.
</item 15>

<item 16>
Mark Lee Ping-bing
Mark Lee Ping-bing (李屏賓; born August 8, 1954) is a Taiwanese cinematographer, photographer and author with over 70 films and 21 international awards to his
credit including 2 Glory Of The Country Awards from the Government Information Office of Taiwan and the president of Taiwan's Light Of The Cinema Award.

 Lee began his film career in 1977 and in 1985 he started his prolific collaboration with Taiwanese filmmaker Hou Hsiao-hsien.

 Known best for his use of natural lighting utilizing real film and graceful camera movement, Lee received the Grand Technical Prize at the Cannes Film Festival
in 2000 for "In the Mood for Love".

 A member of the Academy of Motion Picture Arts and Sciences, Lee was honored with nominations by the American Society of Cinematographers for its 2014 First
Annual Spotlight Award for Best Cinematography for his work on the 2012 film "Renoir" and by the French Academy of Cinema Arts for a Cesar Award for Best
Cinematography in 2014 also for the film "Renoir".
</item 16>

<item 17>
Dust in the Wind (film)
Dust in the Wind is a 1986 film by Taiwanese filmmaker Hou Hsiao-hsien.

 It is based on co-screenwriter Wu Nien-jen's own experiences, and is the final part of Hou's coming-of-age trilogy, with the others being "A Summer at
Grandpa's" (1984) and "The Time to Live and the Time to Die" (1985).
</item 17>

<item 18>
Kenny Hotz
Kenneth Joel "Kenny" Hotz is a Canadian comedy writer, producer, director, actor and comedian.

 Hotz is a "South Park" consultant and writer, creator/star of the Comedy Central television show "Kenny vs. Spenny", creator and writer of the FX series
"Testees", and the creator/star of "Kenny Hotz's Triumph of the Will".

 He has received numerous awards for his television work— from the Academy of Canadian Cinema & Television the Gemini Awards and the Canadian Comedy Awards—and
is a multiple-time film festival award-winner.

 He is also an award-winning "Vice" contributor and Gulf war photo-journalist.
</item 18>

<item 19>
War/Dance
War/Dance is a 2007 American documentary film written and directed by Sean Fine and Andrea Nix Fine and produced by Shine Global's Susan MacLaury, a professor
at Kean University, and Albie Hecht.

 It was nominated for the 2008 Academy Award for Best Documentary Feature and received the Emmy Award for Best Documentary and Best Cinematography in 2010.
</item 19>

<item 20>
Kenny Ortega
Kenneth John "Kenny" Ortega (born April 18, 1950) is an American producer, director, and choreographer.

 He is best known for directing "Hocus Pocus", the "High School Musical" trilogy, "Descendants" and Michael Jackson's "This Is It" concerts.
</item 20>
=== END ITEM id=81f1b732f14898cd ===

=== ITEM id=8c759aa3546e32a7 ===
Gold sentences and facts:
Sentence 0: Dalhousie University (commonly known as Dal) is a public research university in Nova Scotia, Canada, with three campuses in Halifax, a fourth in Bible Hill, and medical teaching facilities in Saint John, New Brunswick.
  Fact 0.0: Dalhousie University, commonly known as Dal, is a public research university.
  Fact 0.1: Dalhousie University is in Nova Scotia, Canada.
  Fact 0.2: Dalhousie University has three campuses in Halifax.
  Fact 0.3: Dalhousie University has a fourth campus in Bible Hill.
  Fact 0.4: Dalhousie University has medical teaching facilities in Saint John, New Brunswick.
Sentence 1: California State Polytechnic University, Pomona (CPP, Cal Poly Pomona, or Cal Poly) is a public polytechnic university located in Pomona, California, United States.
  Fact 1.0: California State Polytechnic University, Pomona is also known as CPP, Cal Poly Pomona, or Cal Poly.
  Fact 1.1: California State Polytechnic University, Pomona is a public polytechnic university.
  Fact 1.2: California State Polytechnic University, Pomona is located in Pomona, California, United States.

Retrieved items:
<item 1>
Cal Poly Pomona Broncos
The Cal Poly Pomona Broncos or Cal Poly Broncos are the athletic sports teams for the California State Polytechnic University, Pomona (Cal Poly Pomona).

 Cal Poly Pomona has 10 varsity sports teams and offers student participation in a wide range of sports including soccer, volleyball, track and field,
basketball, softball, and baseball.

 Cal Poly Pomona participates at the NCAA's Division II (DII) level in the California Collegiate Athletic Association (CCAA).

 The Broncos have 65 CCAA championships and 14 NCAA National Championships.

 Current and former Cal Poly athletes have won 7 Olympic medals (3 gold, 1 silver, and 3 bronze).
</item 1>

<item 2>
Cal Poly Pomona College of Environmental Design
The Cal Poly Pomona College of Environmental Design (CENV) is a college part of the California State Polytechnic University, Pomona (Cal Poly Pomona).

 The college houses over 1,600 students; making it one of largest environmental design programs in the United States.

 The college offers bachelor's degrees in five departments, as well as three master's degree programs.

 It is the only academic unit within the California State University system to be associated with a Pritzker Prize laureate (often referred to as "The Nobel
Prize in Architecture").
</item 2>

<item 3>
University of Delaware
The University of Delaware (colloquially "UD") is the largest university in Delaware.

 The main campus is in Newark, with satellite campuses in Dover, Wilmington, Lewes, and Georgetown.

 It is considered a large institution with approximately 18,500 undergraduate and 4,500 graduate students. UD is a privately governed university which receives
public funding for being a land-grant, sea-grant, space-grant and urban-grant state-supported research institution.
</item 3>

<item 4>
Santa Barbara City College
Santa Barbara City College (SBCC) is a two-year community college that opened in 1909 and is located on a 74 acre campus in the city of Santa Barbara,
California, USA.

 SBCC was named co-winner of the 2013 Aspen Institute Prize for Community College Excellence, earning it a #1 national ranking.

 The college was recognized for its quality and focus in four areas: facilitating underrepresented and minority student success, student learning outcomes,
degree completion and transfer rates, and labor market success in securing good jobs after college.

 Santa Barbara City College was established by the Santa Barbara High School District in 1909, making it one of the oldest community colleges in California.

 The college was discontinued shortly after World War I, and its work largely taken over by the Santa Barbara State Normal School, which became the Santa
Barbara State College, and later, the University of California, Santa Barbara.
</item 4>

<item 5>
East Pole–West Pole divide
The East Pole–West Pole divide in the fields of cognitive psychology and cognitive neuroscience is an intellectual schism between researchers subscribing to the
nativist and empiricist schools of thought.

 The term arose from the fact that much of the theory and research supporting nativism, modularity of mind, and computational theory of mind originated at
several universities located on the East Coast, including Harvard University, the University of Michigan, Massachusetts Institute of Technology, and Tufts
University.

 Conversely, much of the research and theory supporting empiricism, emergentism, and embodied cognition originated at several universities located on the West
Coast, including the University of California, Berkeley, the Salk Institute, and, most notably, the University of California, San Diego.

 In reality, the divide is not so clear, with many universities and scholars on both coasts (as well as the Midwest and around the world) supporting each
position, as well as more moderate positions in between the two extremes.

 The phrase was coined by Jerry Fodor at an MIT conference on cognition, at which he referred to another researcher as a "West Coast theorist," apparently
unaware that the researcher worked at Yale University.
</item 5>

<item 6>
Cal Poly Pomona Broncos women's basketball
The Cal Poly Pomona Broncos women's basketball team is the women's basketball team that represents California State Polytechnic University, Pomona, in Pomona,
California.

 The school's team currently competes in the California Collegiate Athletic Association.
</item 6>

<item 7>
Polytech'Paris-UPMC
Within the French University "Pierre et Marie Curie" (Paris VI) there is an engineering school offering courses backed by research laboratories and leading to a
state-recognised degree.

 The Polytech'Paris-UPMC is a member of the Polytech' Network, which is a network of 11 graduate engineering schools within France's leading science
universities located in Marseille, Nantes, Montpellier, Nice, Grenoble, Paris, Chambéry, Clermont-Ferrand, Orléans, Tours and Lille.
</item 7>

<item 8>
Julian A. McPhee
Julian Aeneas McPhee (February 7, 1896 – November 10, 1967) was the sixth university president of California Polytechnic State University, San Luis Obispo (Cal
Poly SLO) from 1933 to 1966 and the first president of California State Polytechnic University, Pomona (Cal Poly Pomona) from 1938 to 1966.
</item 8>

<item 9>
Dalhousie University
Dalhousie University (commonly known as Dal) is a public research university in Nova Scotia, Canada, with three campuses in Halifax, a fourth in Bible Hill, and
medical teaching facilities in Saint John, New Brunswick.

 Dalhousie offers more than 4,000 courses and 180 degree programs in twelve undergraduate, graduate, and professional faculties.

 The university is a member of the U15, a group of research-intensive universities in Canada.
</item 9>

<item 10>
Falmouth University
Falmouth University (Cornish: Pennskol Aberfala ) is a specialist University for the creative industries based in Falmouth and Penryn, Cornwall, England.

 Founded in 1902, it had previously been the Falmouth School of Art, Falmouth College of Art and Design and then Falmouth College of Arts until it received
taught degree-awarding powers, and the right to use the title "University College", in March 2005.

 In April 2008, University College Falmouth merged with Dartington College of Arts, adding a range of Performance courses to its portfolio.

 On 27 November 2012, a communication was released to the staff and students and local press that 'University College Falmouth is to be granted full university
status in a move that will further its ambition to become one of the top five arts universities in the world.'

 On 9 December 2012, the University College was officially granted full university status by the Privy Council.

 Falmouth University was judged by The Sunday Times to be the UK’s top arts university from 2015-2017.
</item 10>

<item 11>
Commonwealth System of Higher Education
The Commonwealth System of Higher Education is a statutory designation by the Commonwealth of Pennsylvania that confers "state-related" status on four
universities located within the state.

 The designation establishes the schools as an "instrumentality of the commonwealth" and provides each university with annual, non-preferred financial
appropriations in exchange offering tuition discounts to students that are residents of Pennsylvania and a minority state-representation on each school's board
of trustees.

 Legally, however, the universities remain separate and private entities, operating under their own charters, governed by independent boards of trustees, and
with its assets under their own ownership and control thereby retaining much of the freedom and individuality of private institutions, both administratively and
academically.

 It is the only public-private hybrid system of higher education in the United States that is so construed, although Cornell University, the University of
Delaware, and Rutgers University represent alternative types of public-private university hybrids.
</item 11>

<item 12>
Cal Poly Pomona University Library
The Cal Poly Pomona University Library is the main library on the campus of California State Polytechnic University, Pomona (Cal Poly Pomona).

 It has in its collection 670,580 books; 6,883 serial subscriptions and 10,417 audiovisual materials.
</item 12>

<item 13>
California State Polytechnic University, Pomona
California State Polytechnic University, Pomona (CPP, Cal Poly Pomona, or Cal Poly) is a public polytechnic university located in Pomona, California, United
States.

 It is one of two polytechnics in the California State University system.
</item 13>

<item 14>
Santa Barbara High School
Santa Barbara Senior High School, "Home of the Dons," is situated on a 40 acre campus in Santa Barbara, California and is part of the Santa Barbara Unified
School District.

 One of the oldest high schools in California, it was established in 1875, and moved to its current site in 1924.

 Until the creation of two rival high schools in 1959 and 1966, it was the sole public high school serving the city of Santa Barbara.

 In November 2005, its 18th-century Spanish influenced design was named an official California and City historic landmark.

 Today, Santa Barbara High School has an enrollment of roughly 2,200 pupils and certified staff numbering 108.
</item 14>

<item 15>
John D. Odegard School of Aerospace Sciences
The John D. Odegard School of Aerospace Sciences (UND Aerospace) is a multidisciplinary college within the University of North Dakota (UND) in Grand Forks,
North Dakota.

 The school was formed in 1968.

 The majority of the school's fleet of over 120 aircraft is based at nearby Grand Forks International Airport and is the largest fleet of civilian flight
training aircraft in North America.

 UND Aerospace also operates flight training centers in Crookston, Minnesota, and Phoenix, Arizona.

 Today, the school has many aerospace-related programs including commercial aviation (fixed wing and rotorcraft), air traffic control, airport management, Space
Studies, Computer Science, Atmospheric Sciences, and Earth System Science & Policy.

 Currently, the school has over 500 faculty and 1,900 students making it the second largest of UND’s degree-granting colleges.

 The present dean of the school is Dr. Paul Lindseth.
</item 15>

<item 16>
International Polytechnic High School
International Polytechnic High School, commonly abbreviated merely as iPoly, is a public college preparatory demonstration high school (9-12) located on the
California State Polytechnic University, Pomona (Cal Poly Pomona) campus and operated by the Los Angeles County Office of Education (LACOE) in conjunction with
the College of Education and Integrative Studies at the university.

 iPoly's curriculum is fully accredited by the Western Association of Schools and Colleges and is approved by the University of California and California State
University.

 It maintains a unique affiliation with the Los Angeles County High School for the Arts (LACHSA), which is also run by LACOE.

 Since iPoly does not lie in a fixed school district, it draws students from throughout Los Angeles, San Bernardino, Orange and Riverside counties.

 The majority of students come from the Pomona and San Gabriel valleys.

 In 2009 and 2013, iPoly was honored as a California Distinguished School by the California Department of Education.
</item 16>

<item 17>
University of California, Santa Barbara
The University of California, Santa Barbara (commonly referred to as UC Santa Barbara or UCSB) is a public research university and one of the 10 campuses of the
University of California system.

 The main campus is located on a 1022 acre site near Isla Vista, California, United States, 8 mi from Santa Barbara and 100 mi northwest of Los Angeles.

 Tracing its roots back to 1891 as an independent teachers' college, UCSB joined the University of California system in 1944 and is the third-oldest
general-education campus in the system.
</item 17>

<item 18>
University of California, Santa Barbara Library
The University of California, Santa Barbara Library is the university library system of the University of California, Santa Barbara in Santa Barbara,
California.

 The Library includes four facilities: Two libraries (the Main Library and the Music Library) and two annexes (Annex I and Annex II).

 The library has some three million print volumes, 30,000 electronic journals, 34,450 e-books, 900,055 digitized items, five million cartographic items
(including some 467,000 maps and 3.2 million satellite and aerial images), more than 3.7 million pieces of microform, 167,500 sound recordings, and 4,100
manuscripts.

 The Library states that it holds 3.2 mi of manuscript and archival collections.

 According to data collected by the American Library Association, as of July 2010 the UC Santa Barbara Library holds the 99th largest library collection in
America, reporting 2,948,999 volumes.
</item 18>

<item 19>
Cal Poly Pomona College of Engineering
The Cal Poly Pomona College of Engineering is the engineering college at California State Polytechnic University, Pomona (Cal Poly Pomona or Cal Poly) located
in Pomona, California, United States.

 Well known for its "learn by doing" philosophy, the college's motto is: ""making imagination real"".

 Cal Poly has one of the top engineering college among public schools in California and, with over 5,600 students (as of fall 2015), it is also the largest
engineering college in Southern California, the second largest college of engineering in the California State University system, and the seventeenth largest
engineering college in the United States.

 In the 2017 "U.S. News & World Report" the College of Engineering is ranked the 5th best undergraduate program among public universities (11th overall) in the
West for Master's-granting universities, and "has one of the top ranked engineering programs, and graduates roughly 1 of every 14 engineers in the state of
California."
</item 19>

<item 20>
1981 Cal Poly Pomona Broncos football team
The 1981 Cal Poly Pomona Broncos football team represented California State Polytechnic University, Pomona during the 1981 NCAA Division II football season.

 Cal Poly Pomona competed in the California Collegiate Athletic Association (CCAA).
</item 20>
=== END ITEM id=8c759aa3546e32a7 ===

=== ITEM id=7f9ed3e51c0d7a34 ===
Gold sentences and facts:
Sentence 0: "Moho House" is the twenty first episode of the twenty-eighth season of the animated television series "The Simpsons", and the 617th episode of the series overall.
  Fact 0.0: Moho House is the twenty-first episode of the twenty-eighth season of the animated television series The Simpsons.
  Fact 0.1: Moho House is the 617th episode of The Simpsons overall.
  Fact 0.2: The Simpsons is an animated television series.
Sentence 1:  On May 4, 2015, Fox announced that "The Simpsons" had been renewed for season 28.
  Fact 1.0: Fox announced on May 4, 2015.
  Fact 1.1: Fox announced that The Simpsons had been renewed for season 28.

Retrieved items:
<item 1>
Homer to the Max
"Homer to the Max" is the thirteenth episode of "The Simpsons"<nowiki>'</nowiki> tenth season.

 It originally aired on the Fox network in the United States on February 7, 1999.

 In the episode, Homer discovers that a new television show, "Police Cops", has a hero also named Homer Simpson.

 He is delighted with the positive attention he receives because of his name, but when the television character is rewritten from a hero to a bumbling idiot, he
is mocked and taunted, so he changes his name to "Max Power" to rid himself of the negative attention.

 Max gains new friends, and is forced into a protest to prevent a forest from being knocked down.

 In the end, he changes his name back to Homer Simpson.
</item 1>

<item 2>
Moe Szyslak
Morris "Moe" Szyslak is a fictional character from the American animated television series "The Simpsons".

 He is voiced by Hank Azaria and first appeared in the series premiere episode "Simpsons Roasting on an Open Fire".

 Moe is the proprietor and bartender of Moe's Tavern, a Springfield bar frequented by Homer Simpson, Barney Gumble, Carl Carlson, Lenny Leonard, Sam, Larry, and
others.
</item 2>

<item 3>
Moho House
"Moho House" is the twenty first episode of the twenty-eighth season of the animated television series "The Simpsons", and the 617th episode of the series
overall.

 It aired in the United States on Fox on May 7, 2017.
</item 3>

<item 4>
Judge Me Tender
"Judge Me Tender" is the twenty-third episode and season finale of "The Simpsons'" twenty-first season.

 The 464th episode of the series overall, it originally aired on the Fox network in the United States on May 23, 2010.

 In the episode, Moe discovers his talent for judging in competitions and is invited to appear on the show "American Idol".

 Meanwhile, Homer drives Marge crazy when he starts spending too much time at home, and Lisa tries to comfort Santa's Little Helper.
</item 4>

<item 5>
Holiday Special (South Park)
"Holiday Special" is the third episode in the twenty-first season of the American animated television series "South Park".

 The 280th episode of the series overall, it first aired on Comedy Central in the United States on September 27, 2017.
</item 5>

<item 6>
Homer Simpson, This Is Your Wife
"Homer Simpson, This Is Your Wife" is the fifteenth episode of the seventeenth season of the American animated television sitcom "The Simpsons".

 It originally aired on the Fox network in the United States on March 26, 2006, and was watched by around ten million people during that broadcast.

 In the episode, Homer signs the Simpson family up for a reality show in which the mothers of two families switch places.

 Marge gets to live with a friendly man named Charles and his perfect son, while Homer, Bart, and Lisa must spend time with Charles' strict wife Verity.
</item 6>

<item 7>
Homer Simpson
Homer Jay Simpson is a fictional character and the main protagonist of the American animated television series "The Simpsons" as the patriarch of the eponymous
family.

 He is voiced by Dan Castellaneta and first appeared on television, along with the rest of his family, in "The Tracey Ullman Show" short "Good Night" on April
19, 1987.

 Homer was created and designed by cartoonist Matt Groening while he was waiting in the lobby of James L. Brooks' office.

 Groening had been called to pitch a series of shorts based on his comic strip "Life in Hell" but instead decided to create a new set of characters.

 He named the character after his father, Homer Groening.

 After appearing for three seasons on "The Tracey Ullman Show", the Simpson family got their own series on Fox that debuted December 17, 1989.
</item 7>

<item 8>
South Park (season 10)
The tenth season of "South Park", an American animated television series created by Trey Parker and Matt Stone, began airing on March 22, 2006.

 The tenth season concluded after 14 episodes on November 15, 2006.

 This is the first season in which Kenny does not die and the last season featuring Isaac Hayes (the voice of Chef) as Hayes quit the show following the
backlash behind season nine's "Trapped in the Closet" episode.

 This season also had a minor controversy when the Halloween episode "Hell on Earth 2006" depicted "The Crocodile Hunter's" Steve Irwin with a stingray lodged
in his chest getting thrown out of Satan's Halloween party for not being in costume.

 Episode 2 in this season is the last one with the Braniff Airlines logo.

 All the episodes in this season were written and directed by Trey Parker.
</item 8>

<item 9>
SpongeBob SquarePants (season 3)
The third season of the American animated television series "SpongeBob SquarePants", created by Stephen Hillenburg, aired on Nickelodeon from October 5, 2001 to
October 11, 2004, and consists of 20 episodes.

 The series chronicles the exploits and adventures of the title character and his various friends in the fictional underwater city of Bikini Bottom.

 The season was executive produced by series creator Hillenburg, who also acted as the showrunner.

 Hillenburg halted production on the show to work on the 2004 film adaptation of the series, "The SpongeBob SquarePants Movie".

 After production on the film, Hillenburg resigned from the show as its showrunner, and appointed staff writer Paul Tibbitt to overtake the position.

 Season 3 was originally set to end the series after the release of the film, but the success prevented the series from ending, leading to a fourth season.
</item 9>

<item 10>
Mona Leaves-a
"Mona Leaves-a" is the nineteenth episode of "The Simpsons"<nowiki>'</nowiki> nineteenth season.

 It originally aired on the Fox network in the United States on May 11, 2008.

 The episode features the death of Homer's mother, Mona Simpson.

 Homer is reunited with his mother, Mona, but is not willing to forgive her for all the times she left him as a child.

 When she dies, a guilt-ridden Homer attempts to make it up to her by fulfilling her final wishes.

 It was written by Joel H. Cohen and directed by Mike B. Anderson and Ralph Sosa.

 Glenn Close makes her third appearance as Mona Simpson, and Lance Armstrong has a cameo as himself.
</item 10>

<item 11>
White People Renovating Houses
"White People Renovating Houses" is the first episode in the twenty-first season of the American animated television series "South Park".

 It is the 278th episode of the series overall, and first aired on Comedy Central in the United States on September 13, 2017.
</item 11>

<item 12>
SpongeBob SquarePants (season 4)
The fourth season of the American animated television series "SpongeBob SquarePants", created by former marine biologist and animator Stephen Hillenburg, aired
on Nickelodeon from May 6, 2005 to July 24, 2007, and contained 20 episodes, beginning with the episodes "Fear of a Krabby Patty" and "Shell of a Man".

 The series chronicles the exploits and adventures of the title character and his various friends in the fictional underwater city of Bikini Bottom.

 The season was executive produced by series creator Hillenburg, while writer Paul Tibbitt acted as the supervising/co-executive producer and showrunner.

 The show underwent a hiatus on television as Hillenburg halted the production in 2002 to work on the film adaptation of the series, "The SpongeBob SquarePants
Movie".

 Once the film was finalized and the previous season had completed broadcast on television, Hillenburg wanted to end the show, but the success of the series led
to more episodes, so Tibbitt took over Hillenburg's position as showrunner and began working on a fourth season for broadcast in 2005.
</item 12>

<item 13>
List of The Simpsons comics
The following is a list of comic book series based on the animated TV show The Simpsons and published by Bongo Comics in the United States.

 The first comic strips based on "The Simpsons" appeared in 1991 in the magazine "Simpsons Illustrated" (not to be confused with the comic publications from
2012 bearing the same name), which was a companion magazine to the show.

 The comic strips were popular and a one-shot comic book entitled "Simpsons Comics and Stories", containing three different stories, was released in 1993 for
the fans.

 The book was a success and due to this, the creator of "The Simpsons", Matt Groening, and his companions Bill Morrison, Mike Rote, Steve Vance and Cindy Vance
created the publishing company Bongo Comics.

 By the end of 1993, Bongo was publishing four titles: "Simpsons Comics", "Bartman", "Radioactive Man" and "Itchy & Scratchy Comics".
</item 13>

<item 14>
Flaming Moe's
"Flaming Moe's" is the tenth episode of "The Simpsons"' third season.

 It first aired on the Fox network in the United States on November 21, 1991.

 In the episode, Homer tells Moe Szyslak of a secret alcoholic cocktail that includes cough medicine and fire that he calls "Flaming Homer".

 Moe steals the recipe from Homer, renames the drink the "Flaming Moe" and begins selling it at his tavern.

 The drink is a success and boosts business and patronage, but Homer is angry at Moe for his betrayal, and seeks revenge.
</item 14>

<item 15>
List of The Simpsons comics
Since then, many more titles have been published, out of which "Simpsons Comics", "Bart Simpson", "Bart Simpson's Treehouse of Horror", "Simpsons Super
Spectacular", Simpsons Summer Shindig, and "Simpsons Winter Wingding".
</item 15>

<item 16>
The Simpsons (season 28)
The twenty-eighth season of the animated television series "The Simpsons" began airing on Fox in the United States on September 25, 2016, and ended on May 21,
2017.

 On May 4, 2015, Fox announced that "The Simpsons" had been renewed for season 28.
</item 16>

<item 17>
Family Matters
Family Matters is an American sitcom which originated on ABC from September 22, 1989 to May 9, 1997, before moving to CBS from September 19, 1997 to July 17,
1998.

 A spin-off of "Perfect Strangers," the series revolves around the Winslow family, a middle-class African American family living in Chicago, Illinois.

 Midway through the first season, the show introduced the Winslows' nerdy neighbor Steve Urkel (Jaleel White), who quickly became its breakout character and
eventually the show's main character.

 Having run for nine seasons, "Family Matters" became the second longest-running non-animated US sitcom with a predominantly African American cast, behind only
"The Jeffersons" (11).

 Having aired 215 episodes, "Family Matters" is ranked third, behind only "Tyler Perry's House of Payne" (254), and "The Jeffersons" (253).
</item 17>

<item 18>
The Simpsons Spin-Off Showcase
"The Simpsons Spin-Off Showcase" is the twenty-fourth episode of the eighth season of "The Simpsons".

 It originally aired on the Fox network in the United States on May 11, 1997.

 The episode centers on fictional pilot episodes of non-existent television series derived from "The Simpsons", and is a parody of the tendency of networks to
spin off characters from a hit series.

 As such it includes references to many different TV series.

 The first fictional spin-off is "Chief Wiggum P.I.", a cop-drama featuring Chief Wiggum and Seymour Skinner.

 The second is "The Love-matic Grampa", a sitcom featuring Moe Szyslak who receives dating advice from Abraham Simpson, whose ghost is possessing a love testing
machine.

 The final segment is "The Simpson Family Smile-Time Variety Hour", a variety show featuring the Simpson family except for Lisa, who has been replaced.
</item 18>

<item 19>
The Squirt and the Whale
"The Squirt and the Whale" is the nineteenth episode of "The Simpsons" twenty-first season.

 The 460th episode of the series overall, it originally aired on the Fox network in the United States on April 25, 2010.

 In the episode, the Simpson family attempt to save a beached whale that washed up onshore, only for it to die.
</item 19>

<item 20>
Rhoda
Rhoda was an American sitcom starring Valerie Harper which aired a total of 109 half-hour episodes and one hour-long episode over five seasons from September 9,
1974 to December 9, 1978.

 The show was a spin-off of "The Mary Tyler Moore Show", in which Harper between the years 1970 and 1974 had played the role of Rhoda Morgenstern, a spunky,
weight-conscious, flamboyantly fashioned Jewish neighbor and native New Yorker in the role of Mary Richards' best friend.

 After four seasons, Rhoda left Minneapolis and returned to her original hometown of New York City.

 The series was the winner of two Golden Globes and two Emmy Awards.
</item 20>
=== END ITEM id=7f9ed3e51c0d7a34 ===
