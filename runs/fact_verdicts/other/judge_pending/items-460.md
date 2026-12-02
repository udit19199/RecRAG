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

=== ITEM id=3b40af14e02825c6 ===
Gold sentences and facts:
Sentence 0: The Astros played in the NL from 1962 to 2012 . They played in the West Division from 1969 to 1993 , and the Central Division from 1994 to 2012 . While a member of the NL , the Astros played in one World Series , in 2005 , against the Chicago White Sox , in which they were swept in four games . In 2017 , they became the first franchise in MLB history to have won a pennant in both the NL and the AL , when they defeated the New York Yankees in the ALCS . They subsequently won the 2017 World Series against the Los Angeles Dodgers , winning four games to three , earning the team , and Texas , its first World Series title .
  Fact 0.0: The Astros played in the NL from 1962 to 2012.
  Fact 0.1: The Astros played in the West Division from 1969 to 1993.
  Fact 0.2: The Astros played in the Central Division from 1994 to 2012.
  Fact 0.3: While a member of the NL, the Astros played in one World Series, in 2005.
  Fact 0.4: The Astros played the 2005 World Series against the Chicago White Sox.
  Fact 0.5: The Astros were swept in four games in the 2005 World Series.
  Fact 0.6: In 2017, the Astros became the first franchise in MLB history to have won a pennant in both the NL and the AL.
  Fact 0.7: In 2017, the Astros defeated the New York Yankees in the ALCS.
  Fact 0.8: The Astros subsequently won the 2017 World Series against the Los Angeles Dodgers.
  Fact 0.9: The Astros won the 2017 World Series by winning four games to three.
  Fact 0.10: The 2017 World Series title was the first World Series title for the team.
  Fact 0.11: The 2017 World Series title was the first World Series title for Texas.

Retrieved items:
<item 1>
The 101–61 Astros won their first AL West title since 2001, beat Boston and the Yankees to reach the World Series, then defeated the Dodgers in seven games for
the franchise’s first championship. They became the first MLB team to win pennants in both leagues. Wearing “Houston Strong” patches after Hurricane Harvey,
they celebrated with a citywide parade. José Altuve won AL MVP after batting .346 and recording his fourth straight 200-hit season.
</item 1>

<item 2>
2005 World Series
With the Astros on the verge of clinching their first ever National League pennant in Game 5 , Albert Pujols hit a mammoth three - run home run off Brad Lidge
in the top of the ninth inning to take the lead , and subsequently stave off elimination . However , behind NLCS MVP Roy Oswalt , the Astros were able to defeat
the Cards 5 -- 1 in Game 6 and earned a trip to the World Series . This was the Astros ' first World Series appearance in franchise history . Matchups ( edit )
Game 1 ( edit ) Saturday , October 22 , 2005 7 : 05 pm ( CDT ) at U.S.
</item 2>

<item 3>
2005 World Series
People really cheering me . I had tears in my eyes . To really know the fans cared that much about me -- it was a great feeling . One of my proudest moments in
the game . '' Houston Astros ( edit ) Main article : 2005 Houston Astros season The Houston Astros won the Wild Card for the second straight year , once again
clinching it on the final day of the season . The Astros embarked on a memorable Division Series rematch against the Atlanta Braves . With the Astros in the
lead two games to one , the teams played an eighteen - inning marathon in Game 4 , which was the longest ( in both time and innings played ) postseason game in
history . In this game , Roger Clemens made only the second relief appearance of his career , and the first in postseason play . Chris Burke 's walk - off home
run ended the game in the bottom of the eighteenth . For the second straight year , the Astros played the St. Louis Cardinals in the League Championship Series
. Like the White Sox , the Astros dropped Game 1 , but were able to regroup and win Games 2 -- 4 .
</item 3>

<item 4>
The 2017 World Series (October 24–November 1) pitted the 104-win Los Angeles Dodgers against the 101-win Houston Astros, with home-field advantage determined by
regular-season record for the first time. Houston won 4–3, earning its first franchise championship and making history as Texas’s first World Series-winning
team. George Springer was MVP, tying the single-series record with five home runs. The teams combined for a record 25 homers, including eight in Game
</item 4>

<item 5>
Houston Astros
45s ( 1962 -- 1964 ) Other nicknames ' Stros Ballpark Minute Maid Park ( 2000 -- present ) Astrodome ( 1965 -- 1999 ) Colt Stadium ( 1962 -- 1964 ) Major league
titles World Series titles ( 1 ) 2017 AL Pennants ( 1 ) 2017 NL Pennants ( 1 ) 2005 AL West Division titles ( 1 ) 2017 NL West / Central Division titles ( 6 )
1980 1986 1997 1998 1999 2001 Wild card berths ( 3 ) 2005 2015 The Astros also qualified for the postseason in the strike - split 1981 season , losing to the
Los Angeles Dodgers in the NLDS . Front office Owner ( s ) Jim Crane Manager A.J. Hinch General Manager Jeff Luhnow President of Baseball Operations Reid Ryan
The Houston Astros are an American professional baseball team based in Houston , Texas .
</item 5>

<item 6>
The Houston Astros defeated the Los Angeles Dodgers 4–3 in the 2017 World Series, played October 24–November 1. A.J. Hinch’s Astros (101–61) beat Dave Roberts’s
Dodgers (104–58) in seven games, after winning the ALCS and NLCS respectively. Houston’s George Springer was MVP, tying a World Series record with five home
runs.
</item 6>

<item 7>
Houston Astros
In 2017 , they became the first franchise in MLB history to have won a pennant in both the NL and the AL , when they defeated the New York Yankees in the ALCS .
They subsequently won the 2017 World Series against the Los Angeles Dodgers , winning four games to three , earning the team , and Texas , its first World
Series title . Contents ( hide ) 1 Franchise history 1.1 Major League Baseball comes to Texas 1.2 1962 -- 1964 : The Colt . 45s 1.3 1965 -- 1970 : The Great
Indoors 1.4 1971 -- 1974 : The boys in orange 1.4.
</item 7>

<item 8>
2017 World Series
Houston Astros ( edit ) Main article : 2017 Houston Astros season The Astros wore a patch during the 2017 World Series in support of Hurricane Harvey victims in
Houston With a 101 -- 61 regular season record , the team won its first American League West title since moving from the National League Central starting in its
2013 season , and their first division title since 2001 . In the American League Division Series , they defeated the Boston Red Sox in four games and then
defeated the New York Yankees in the American League Championship Series ( ALCS ) in seven games . This was their second World Series appearance and first since
2005 , when they were swept in four games by the Chicago White Sox . They became the first team in history to make it to the World Series as members of both the
National League and the American League . The city of Houston in August 2017 suffered record flooding from Hurricane Harvey . The team began to wear patches
which had the logo of the team with the word `` Strong '' on the bottom of the patch , as well as promoting the hashtag Houston Strong . Manager A.J.
</item 8>

<item 9>
The Houston Astros won the 2017 World Series, led by manager A.J. Hinch. George Springer was World Series MVP, José Altuve AL MVP, and Justin Verlander ALCS
MVP. The roster included Carlos Correa, Alex Bregman, Carlos Beltrán, Dallas Keuchel, and Charlie Morton. The text also lists Astros retired numbers, former
managers and notable players, plus 2017 MLB events including the draft, All-Star Game, Little League Classic, and
</item 9>

<item 10>
Houston Astros
The contributions of the other starters -- Brandon Backe ( 10 -- 8 , 4.76 ) and rookie starters Ezequiel Astacio ( 3 -- 6 , 5.67 ) and Wandy Rodríguez ( 10 --
10 , 5.53 ) -- were less remarkable , but enough to push the Astros into position for a playoff run . The Astros won a wild card berth on the final day of the
regular season , becoming the first team since the world champion 1914 Boston Braves to qualify for the postseason after being 15 games under . 500 . The Astros
won the National League Division Series against the Atlanta Braves , 3 - 1 , with a game four that set postseason records for most innings ( 18 ) , most players
used by a single team ( 23 ) , and longest game time ( 5 hours and 50 minutes ) . Trailing by a score of 6 - 1 , Lance Berkman hit an eighth inning grand slam
to narrow the score to 6 -- 5 . In the bottom of the ninth , catcher Brad Ausmus , hit a game tying home run that allowed the game to continue in extra innings
.
</item 10>

<item 11>
2017 World Series
With the Astros and Dodgers having waited a combined 84 years for a championship ( the Dodgers last won the World Series in 1988 , and the Astros had never won
since their 1962 formation ) , this was the third straight year in which the World Series teams had waited a combined 50 years or more to win a World Series ,
following 2015 at 59 years and 2016 at 176 years . Both teams had not lost at home this postseason leading to the World Series . The two teams did not meet in
interleague play during the regular season . Los Angeles Dodgers ( edit ) Main article : 2017 Los Angeles Dodgers season The Dodgers held a 91 -- 36 record
through August 25 . However , a late season slump , in which the team lost 20 of 25 games ( highlighted by 11 straight losses ) , led to questions about whether
the Dodgers would succeed in the postseason . Despite the slump , the team recovered to win eight of its final ten regular season games , securing their fifth
consecutive National League West title and home field advantage throughout the playoffs .
</item 11>

<item 12>
The Astros won the 2005 NL Wild Card, then beat Atlanta in an 18-inning Division Series Game 4, ending it with Chris Burke’s walk-off homer. In the NLCS, they
recovered from Albert Pujols’s go-ahead three-run homer in Game 5 to beat St. Louis in Game 6; Roy Oswalt was series MVP. Houston reached its first World Series
but was swept by the Chicago White Sox, who won all four games. One player recalled fans
</item 12>

<item 13>
The Houston Astros won their first World Series championship in 2017 under manager A.J. Hinch, adding an American League pennant to their 2005 National League
pennant. They have eight division titles and three wild-card titles. Key 2017 executives included owner Jim Crane, president Reid Ryan, and general manager Jeff
Luhnow. Their main rivals are the Texas Rangers. The team’s minor-league affiliates ranged from the Fresno Grizzlies to the GCL Astros; broadcasts featured AT&T
</item 13>

<item 14>
Houston Astros
2015 : sudden success and a return to the playoffs ( edit ) This section needs additional citations for verification . Please help improve this article by
adding citations to reliable sources . Unsourced material may be challenged and removed . ( August 2015 ) ( Learn how and when to remove this template message )
After a slow start , the Astros took over first place in the AL West on April 19 and stayed there until shortly before the All - Star Break in mid-July . The
Astros retook first place on July 29 , but fell from first on September 15 . In September 2015 , four men died who had been closely associated with the team :
Yogi Berra , Gene Elston , Milo Hamilton , and John McMullen . McMullen and Hamilton passed on the same Thursday , September 17 , 2015 , Elston on September 5th
, and Berra on September 22 . McMullen , after being a co-owner of the New York Yankees , purchased the Astros in 1979 . He also brought Nolan Ryan to the
Astros . In 1980 , the Astros played the Philadelphia Phillies for the NL pennant with Gene Elston on the radio .
</item 14>

<item 15>
Houston Astros
Though he had asserted a desire to remain with the Astros , Beltrán signed a long - term contract with the New York Mets on January 9 , 2005 . 2005 : first
World Series in Texas ( edit ) Main article : 2005 Houston Astros season In 2005 , the Astros started poorly and found themselves with a 15 - 30 record in late
May . The Houston Chronicle had written them off with a tombstone emblazoned with `` RIP 2005 Astros '' . However , from that low point until the end of July ,
Houston went 42 -- 17 and found themselves in the lead for an NL wild card spot . July saw the best single month record in the club 's history at 22 - 7 .
Offensive production had increased greatly after a slow start in the first two months . The Astros had also developed an excellent pitching staff , anchored by
Roy Oswalt ( 20 -- 12 , 2.94 ) , Andy Pettitte ( 17 -- 9 , 2.39 ) , and Roger Clemens ( 13 -- 8 with a league - low ERA of only 1.87 ) .
</item 15>

<item 16>
2005 World Series
The Astros were attempting to become the fourth consecutive wild card team to win the Series , following the Anaheim Angels ( 2002 ) , Florida Marlins ( 2003 )
and Boston Red Sox ( 2004 ) . Both teams were attempting to overcome decades of disappointment , with a combined 132 years between the two teams without a title
. The Astros were making their first Series appearance in 44 years of play , while the White Sox had waited exactly twice as long for a title , having last won
the Series in 1917 , and had not been in the Series since 1959 , three years before the Astros ' inaugural season . Like the 1982 World Series between the St.
Louis Cardinals and the Milwaukee Brewers , the 2005 World Series is one of only two World Series in the modern era ( 1903 -- present ) with no possibility for
a rematch between the two opponents , because the Astros moved to the American League in 2013 . However , the Brewers did meet the Cardinals in the 2011
National League Championship Series .
</item 16>

<item 17>
The Chicago White Sox swept the Houston Astros 4–0 in the 2005 World Series, ending Chicago’s title drought dating to 1917 and winning its first pennant since
1959. The Astros, making their first Series appearance in 44 seasons, sought to become the fourth straight wild-card champion. The teams had gone a combined 132
years without a title. Houston’s later move to the American League made a World Series rematch impossible.
</item 17>

<item 18>
Houston Astros
Cellular Field in Chicago and the final two in Houston . Game 3 marked the first World Series game held in the state of Texas , and was the longest game in
World Series history , lasting 5 hours and 41 minutes . This World Series was marked by a controversy involving the Minute Maid Park roof . MLB & Commissioner
Bud Selig insisted that the Astros must play with the roof open which mitigated the intensity and enthusiasm of the cheering Astros fans . 2006 -- 2010 : the
decline ( edit ) In the 2006 offseason , the team signed Preston Wilson and moved Berkman to first base , ending the long tenure of Jeff Bagwell . The Astros
renewed the contract with Clemens and traded two minor league prospects to the Tampa Bay Devil Rays for left - handed hitter Aubrey Huff . By August , Preston
Wilson complained about his playing time after the return of Luke Scott from AAA Round Rock . The Astros released Wilson and he was signed by St. Louis . A
dramatic season end included wins in 10 of their last 12 games , but the Astros missed a playoff appearance when they lost the final game of the season to the
Atlanta Braves .
</item 18>

<item 19>
Houston Astros
They finished 101 -- 61 , with a 21 - game lead in the division , and faced the Red Sox in the first round of the AL playoffs . The Astros defeated the Red Sox
three games to one , and advanced to the American League Championship Series against the New York Yankees . The Astros won the ALCS four games to three , and
advanced to the World Series to play against the Los Angeles Dodgers . The Astros defeated the Dodgers in the deciding seventh game of the World Series ,
winning the first championship in franchise history . The city of Houston celebrated the team 's accomplishment with a parade on the afternoon of November 3 ,
2017 . Houston 's Independent School District gave the students and teachers the day off to watch the parade . On November 16 , 2017 Jose Altuve was named the
American League Most Valuable Player , capping off a historic season in which he accumulated 200 hits for the fourth consecutive season , led the majors with a
. 346 BA , and was the unquestioned clubhouse leader of the World Series Champions .
</item 19>

<item 20>
The 101-win Houston Astros beat the 104-win Los Angeles Dodgers 4–3 in the 2017 World Series, securing their first championship and becoming the first MLB team
to win pennants in both leagues. The seven-game series featured a record 25 home runs and a dramatic 13–12, five-hour Game 5. George Springer, who hit five
homers, was Series MVP; José Altuve won AL MVP, and Justin Verlander earned ALCS MVP after joining Houston in
</item 20>
=== END ITEM id=3b40af14e02825c6 ===

=== ITEM id=b7d9829ba3943c3c ===
Gold sentences and facts:
Sentence 0: Aspidistra is a genus of flowering plants in the family Asparagaceae, subfamily Nolinoideae, native to eastern and southeastern Asia, particularly China and Vietnam.
  Fact 0.0: Aspidistra is a genus of flowering plants.
  Fact 0.1: Aspidistra is in the family Asparagaceae.
  Fact 0.2: Aspidistra is in the subfamily Nolinoideae.
  Fact 0.3: Aspidistra is native to eastern Asia.
  Fact 0.4: Aspidistra is native to southeastern Asia.
  Fact 0.5: Aspidistra is particularly native to China.
  Fact 0.6: Aspidistra is particularly native to Vietnam.
Sentence 1: Cyrtanthus is a genus of perennial, herbaceous and bulbous plants in the family Amaryllidaceae, subfamily Amaryllidoideae.
  Fact 1.0: Cyrtanthus is a genus of perennial plants.
  Fact 1.1: Cyrtanthus is a genus of herbaceous plants.
  Fact 1.2: Cyrtanthus is a genus of bulbous plants.
  Fact 1.3: Cyrtanthus is in the family Amaryllidaceae.
  Fact 1.4: Cyrtanthus is in the subfamily Amaryllidoideae.

Retrieved items:
<item 1>
Ardisia
Ardisia (coralberry or marlberry) is a genus of flowering plants in the family Primulaceae.

 It was in the former Myrsinaceae family now recognised as the myrsine sub-family Myrsinoideae.

 They are distributed in the Americas, Asia, Australia, and the Pacific Islands, mainly in the tropics.

 There are 400 to 500 species.
</item 1>

<item 2>
Caladium
Caladium is a genus of flowering plants in the family Araceae.

 They are often known by the common name elephant ear (which they share with the closely related genera "Alocasia", "Colocasia", and "Xanthosoma"), Heart of
Jesus, and Angel Wings.

 There are over 1000 named cultivars of "Caladium bicolor" from the original South American plant.
</item 2>

<item 3>
Aspidistra
Aspidistra is a genus of flowering plants in the family Asparagaceae, subfamily Nolinoideae, native to eastern and southeastern Asia, particularly China and
Vietnam.

 They grow in shade under trees and shrubs.

 Their leaves arise more or less directly from ground level, where their flowers also appear.

 The number of species known has increased considerably from the 1980s onwards, with around 100 accepted as of July 2013 . "

Aspidistra elatior" is common worldwide as a foliage house plant that is very tolerant of neglect.

 It and other species can also be grown in shade outside, where they are generally hardy to -5 C .
</item 3>

<item 4>
Eucryphia
Eucryphia is a small genus of trees and large shrubs native to the south temperate regions of South America and coastal eastern Australia.

 Sometimes placed in a family of their own, the Eucryphiaceae, more recent classifications place them in the Cunoniaceae.

 There are seven species, two in South America and five in Australia, and several named hybrids.

 They are mostly evergreen though one species ("E. glutinosa") is usually deciduous.
</item 4>

<item 5>
Nerine masoniorum
Nerine masoniorum is a species of flowering plant in the family Amaryllidaceae, subfamily Amaryllidoideae, native to the eastern Cape Province of South Africa.

 It is a bulbous perennial.

 "N. masoniorum" belongs to the group of nerines that have narrow evergreen foliage.

 The thread-like leaves reach a length of 25 cm or more.

 The flowering stem is 15–25 cm tall, with up to 11 flowers arranged in an umbel.

 Each flower has six narrow pink tepals with wavy edges.

 It flowers in late summer in cultivation, the first of the nerines to do so.
</item 5>

<item 6>
Cyrtanthus
Cyrtanthus is a genus of perennial, herbaceous and bulbous plants in the family Amaryllidaceae, subfamily Amaryllidoideae.
</item 6>

<item 7>
Amarylloidinae
Amarylloidinae is a now obsolete informal name for an "infrafamily" within the Amaryllidaceae (Amaryllis) family, erected by Hamilton Traub.

 This grouping was designed to fill a perceived gap between the formal rank of subfamily and tribes.

 In his treatment of this family, he divided it first into four subfamiles.

 Within subfamily Amarylloideae he then divided his sixteen tribes into two infrafamilies, Amarylloidinae (12 tribes) and Pancratioidinae (4 tribes), both of
which were subsequently demonstrated to be polyphyletic, and hence were abandoned by Dahlgren, who used no rank between family and tribe.

 On the other hand, he also used a much more restricted Amaryllidaceae corresponding to Traub's subfamily Amarylloideae.

 Thus Traub's Amarylloideae most closely resembles subfamily Amaryllidoideae "sensu" APGIII.
</item 7>

<item 8>
Haemodoraceae
Haemodoraceae is a family of perennial herbaceous flowering plants with 14 genera and 102 known species.

 It is sometimes known as the "bloodwort family".

 Primarily a Southern Hemisphere family, they are found in South Africa, Australia and New Guinea, and in the Americas (from SE U.S.A. to tropical South
America).

 Perhaps the best known are the widely cultivated and unusual kangaroo paws from Australia, of the two closely related genera "Anigozanthos" and "Macropidia".
</item 8>

<item 9>
Lycoris radiata
Lycoris radiata, known as red spider lily, red magic lily, or equinox flower, is a plant in the amaryllis family, Amaryllidaceae, subfamily Amaryllidoideae.

 Originally from China, Korea and Nepal, it was introduced into Japan and from there to the United States and elsewhere.

 It is considered naturalized in Seychelles and in the Ryukyu Islands.

 It flowers in the late summer or autumn, often in response to heavy rainfall.

 The common name hurricane lily refers to this characteristic, as do other common names, such as resurrection lily; these may be used for the genus as a whole.
</item 9>

<item 10>
Hippeastrinae
Hippeastrinae is a subtribe of plants classified under the tribe Hippeastreae.

 It belongs to the subfamily Amaryllidoideae of the Amaryllis family (Amaryllidaceae).
</item 10>

<item 11>
Caryophyllales
Caryophyllales ( ) is an order of flowering plants that includes the cacti, carnations, amaranths, ice plants, beets, and many carnivorous plants.

 Many members are succulent, having fleshy stems or leaves.
</item 11>

<item 12>
Clinantheae
Clinantheae is a tribe (in the family Amaryllidaceae, subfamily Amaryllidoideae), where it forms part of the Andean clade, one of two American clades.

 The tribe was described in 2000 by Alan Meerow "et al." as a result of a molecular phylogenetic study of the American Amaryllidoideae.

 This demonstrated that the Stenomesseae tribe, including the type genus "Stenomesson" was polyphyletic.

 Part of the tribe segregated with the Eucharideae and were submerged into it, while the other part formed a unique subclade.

 Since the type species of "Stenomesson" was not part of the second sublclade it was necessary to form a new name for the remaining species together with the
other genera that remained.

 This was "Clinanthus", the oldest name for these species, and consequently the tribe Clinantheae.
</item 12>

<item 13>
Hymenocallideae
Hymenocallideae is a tribe (in the family Amaryllidaceae, subfamily Amaryllidoideae), where it forms part of the Andean clade, one of two American clades.

 The tribe was originally recognised by both Meerow (1995) and the Muller-Doblies' (1996).

 Its phylogenetic position within the Amaryllidoideae was established by Meerow "et al." in 2000, while in-depth infratribal relationships were established in
2002.
</item 13>

<item 14>
Arnebia
Arnebia is a genus of flowering plants in the family Boraginaceae.
</item 14>

<item 15>
Huernia
The genus Huernia (family Apocynaceae, subfamily Asclepiadoideae) consists of stem succulents from Eastern and Southern Africa, first described as a genus in
1810.

 The flowers are five-lobed, usually somewhat more funnel- or bell-shaped than in the closely related genus "Stapelia", and often striped vividly in contrasting
colours or tones, some glossy, others matt and wrinkled depending on the species concerned.

 To pollinate, the flowers attract flies by emitting a scent similar to that of carrion.

 The genus is considered close to the genera "Stapelia" and "Hoodia".

 The name is in honour of Justin Heurnius (1587–1652) a Dutch missionary who is reputed to have been the first collector of South African Cape plants.

 His name was actually mis-spelt by the collector.
</item 15>

<item 16>
Ammocharis
Ammocharis is a small genus from sub-Saharan Africa, in the Amaryllidaceae family (subfamily Amaryllidoideae) which includes 7 species distributed in Africa.

 The plant grows as a succulent, above-ground bulb, preferring seasonally wet, hot, sandy soils and full sun.
</item 16>

<item 17>
Traubiinae
Traubiinae is a subtribe of plants classified under the tribe Hippeastreae.

 It belongs to the subfamily Amaryllidoideae of the Amaryllis family (Amaryllidaceae).
</item 17>

<item 18>
Alismataceae
The water-plantains (Alismataceae) are a family of flowering plants, comprising 11 genera and between 85 and 95 species.

 The family has a cosmopolitan distribution, with the greatest number of species in temperate regions of the Northern Hemisphere.

 Most of the species are herbaceous aquatic plants growing in marshes and ponds.
</item 18>

<item 19>
Aizoaceae
Aizoaceae (the fig-marigold family) is a large family of dicotyledonous flowering plants containing 135 genera and about 1900 species.

 They are commonly known as stone plants or carpet weeds.

 They are often called vygies in South Africa and New Zealand.

 Species that resemble stones or pebbles are sometimes called mesembs.

 Several species are known as ice plants because of the glistening globular bladder cells covering their stems, fruit and leaves, "... they sparkle like ice
crystals."
</item 19>

<item 20>
Strobilanthes
Strobilanthes is a genus of about 350 species of flowering plants in the family Acanthaceae, mostly native to tropical Asia and Madagascar, but with a few
species extending north into temperate regions of Asia.

 Many species are cultivated for their 2-lipped, hooded flowers in shades of blue, pink, white and purple.

 Most are frost-tender and require protection in frost-prone areas.
</item 20>
=== END ITEM id=b7d9829ba3943c3c ===

=== ITEM id=b2843aaf066e5ff3 ===
Gold sentences and facts:
Sentence 0:  He has had a cameo acting role as a tailor in The Wolf of Wall Street, and The Good Shepherd.
  Fact 0.0: The person referred to as 'He' has had a cameo acting role as a tailor in The Wolf of Wall Street.
  Fact 0.1: The person referred to as 'He' has had a cameo acting role as a tailor in The Good Shepherd.
Sentence 1: The Wolf of Wall Street is a 2013 American biographical black comedy crime film directed by Martin Scorsese and written by Terence Winter, based on the memoir of the same name by Jordan Belfort.
  Fact 1.0: The Wolf of Wall Street is a 2013 film.
  Fact 1.1: The Wolf of Wall Street is American.
  Fact 1.2: The Wolf of Wall Street is a biographical black comedy crime film.
  Fact 1.3: The Wolf of Wall Street was directed by Martin Scorsese.
  Fact 1.4: The Wolf of Wall Street was written by Terence Winter.
  Fact 1.5: The Wolf of Wall Street is based on the memoir of the same name by Jordan Belfort.

Retrieved items:
<item 1>
Leonard Schrader
Leonard Schrader (November 30, 1943 – November 2, 2006) was an American screenwriter and director, most notable for his ability to write Japanese language films
and for his many collaborations with his brother, Paul Schrader.

 He earned an Academy Award Nomination for the screenplay he wrote for the film "Kiss of the Spider Woman".
</item 1>

<item 2>
Rick Carter
Rick Carter (born 1950) is an American production designer and art director.

 He is known for his work in the film "Forrest Gump", which earned him an Oscar nomination, as well as numerous nominations of other awards for his work in
"Amistad" and "A.I. Artificial Intelligence".

 Other films include "Cast Away", "War of the Worlds", "What Lies Beneath", "Jurassic Park", "Avatar", and "Back to the Future Part II" and "Part III".

 Many of the films that he has worked on are directed by Steven Spielberg or Robert Zemeckis.

 For his part in the Art Direction of "Avatar", he was awarded the Academy Award for Best Production Design alongside Robert Stromberg and Kim Sinclair.

 In 2013, Carter won his second Academy Award, for production design on Steven Spielberg's biopic, "Lincoln".
</item 2>

<item 3>
Loveleen Tandan
Loveleen Tandan is an Indian film director and casting director.

 She is the "Co-Director: India" of the four time Golden Globe, seven time BAFTA Award and eight Academy Award winning (including best picture) "Slumdog
Millionaire" (2008), for which she shared a New York Film Critics Online Award, Rotterdam International Film Festival Award and Amanda Awards, Norway, of "Best
Director" with Danny Boyle.

 She has also been the Casting Director for several other films, including the Golden Lion winning and Golden Globe nominated "Monsoon Wedding" (2001) and the
BAFTA Award nominated "Brick Lane" (2007).

 She has been a Casting Consultant for the Gotham Award and Independent Spirit Award nominated film "The Namesake" (2007).
</item 3>

<item 4>
The Straight Story
The Straight Story is a 1999 internationally co-produced biographical road drama film directed by David Lynch.

 The film was edited and produced by Mary Sweeney, Lynch's longtime partner and co-worker.

 She co-wrote the script with John E. Roach.

 The film is based on the true story of Alvin Straight's 1994 journey across Iowa and Wisconsin on a lawn mower.

 Alvin (Richard Farnsworth) is an elderly World War II veteran who lives with his daughter Rose (Sissy Spacek), a kind woman with an intellectual disability.

 When he hears that his estranged brother Lyle (Harry Dean Stanton) has suffered a stroke, Alvin makes up his mind to go visit him and hopefully make amends
before he dies.

 Because Alvin's legs and eyes are too impaired for him to receive a driving license, he hitches a trailer to his recently purchased thirty-year-old John Deere
110 Lawn Tractor, having a maximum speed of about 5 miles per hour, and sets off on the 240 mile journey from Laurens, Iowa to Mount Zion, Wisconsin.
</item 4>

<item 5>
Us (film)
Us is a 1991 television movie broadcast on CBS, produced, written and directed by Michael Landon.

 Landon also starred in the film, along with Barney Martin and Casey Peterson.

 It was a pilot for what would have been Landon's fourth consecutive television series; Landon's death that year precluded its going ahead.

 Landon played Jeff Hayes, a man just released from prison after serving many years due to being wrongfully convicted of killing a wealthy man's wife.
</item 5>

<item 6>
Selma (film)
Selma is a 2014 American historical drama film directed by Ava DuVernay and written by Paul Webb.

 It is based on the 1965 Selma to Montgomery voting rights marches led by James Bevel, Hosea Williams, Martin Luther King, Jr. and John Lewis.

 The film stars actors David Oyelowo as King, Tom Wilkinson as President Lyndon B. Johnson, Tim Roth as George Wallace, Carmen Ejogo as Coretta Scott King and
Common as Bevel.
</item 6>

<item 7>
The Life of Emile Zola
The Life of Emile Zola is a 1937 American biographical film about French author Émile Zola, played by Paul Muni and directed by William Dieterle.

 It has the distinction of being the second biographical film to win the Oscar for Best Picture.

 It premiered at the Los Angeles Carthay Circle Theatre to great success both critically and financially.

 Contemporary reviews cited it the best biographical film made up to that time.

 In 2000, it was selected for preservation in the United States National Film Registry by the Library of Congress as being "culturally, historically, or
aesthetically significant".
</item 7>

<item 8>
Million Dollar Arm
Million Dollar Arm is a 2014 American biographical sports drama film directed by Craig Gillespie and produced by Walt Disney Pictures from a screenplay written
by Thomas McCarthy.

 The film is based on the true story of baseball pitchers Rinku Singh and Dinesh Patel who were discovered by sports agent J. B. Bernstein after winning a
reality show competition.
</item 8>

<item 9>
A Walk in the Woods (film)
A Walk in the Woods is a 2015 American biographical comedy-drama film directed by Ken Kwapis, based on the 1998 book/memoir of the same name by Bill Bryson.

 The film stars Robert Redford, Nick Nolte and Emma Thompson.

 The film was released on September 2, 2015, by Broad Green Pictures.
</item 9>

<item 10>
The Wolf of Wall Street (2013 film)
The Wolf of Wall Street is a 2013 American biographical black comedy crime film directed by Martin Scorsese and written by Terence Winter, based on the memoir
of the same name by Jordan Belfort.

 It recounts Belfort's perspective on his career as a stockbroker in New York City and how his firm Stratton Oakmont engaged in rampant corruption and fraud on
Wall Street that ultimately led to his downfall.

 Leonardo DiCaprio (who was also a producer) stars as Belfort, with Jonah Hill as his business partner and friend Donnie Azoff, Margot Robbie as his wife Naomi
Lapaglia and Kyle Chandler as Patrick Denham, the FBI agent who tries to bring him down.

 Matthew McConaughey, Rob Reiner, Jon Favreau, Joanna Lumley and Jean Dujardin also star.
</item 10>

<item 11>
Leonard Logsdail
Leonard Logsdail (born September 11, 1950 in London, England) is a bespoke tailor, based in Manhattan, New York, specializing in men's suits.

 He is described as one of the finest bespoke tailors in the men’s suit business.

 All of Logsdail's suits are crafted and perfected on-site in his New York City location.

 He is credited for making Savile Row tailoring a local option in New York.

 Logsdail is known for creating high-end suits, including lining jackets with Hermes silk scarves.

 CNBC talk show host, economist and fashion icon Larry Kudlow has his suits made by Leonard Logsdail.

 Logsdail has created suits for award-winning films, and is recognized as one of cinema's most sought-after tailors.

 Logsdail has collaborated with esteemed film directors Steven Spielberg, Robert de Niro, Oliver Stone, Ridley Scott, and Martin Scorcese.

 He has had a cameo acting role as a tailor in The Wolf of Wall Street, and The Good Shepherd.
</item 11>

<item 12>
The Man from Snowy River (1982 film)
The Man from Snowy River is a 1982 Australian drama film based on the Banjo Paterson poem "The Man from Snowy River".

 The film had a cast including Kirk Douglas in a dual role as the brothers Harrison (a character who appeared frequently in Paterson's poems) and Spur, Jack
Thompson as Clancy, Tom Burlinson as Jim Craig, Sigrid Thornton as Harrison's daughter Jessica, Terence Donovan as Jim's father Henry Craig, and Chris Haywood
as Curly.
</item 12>

<item 13>
McFarland, USA
McFarland, USA (also known as McFarland) is a 2015 American sports drama film directed by Niki Caro, produced by Mark Ciardi and Gordon Gray, written by
Christopher Cleveland, Bettina Gilois and Grant Thompson with music composed by Antônio Pinto.

 The film was co-produced by Walt Disney Pictures and Mayhem Pictures.

 Based on the true story of a 1987 cross country team from a mainly Latino high school in McFarland, California, the film stars Kevin Costner as Jim White, the
school's coach, who leads the team to win a state championship.

 The film also stars Maria Bello and Morgan Saylor.
</item 13>

<item 14>
Dash and Lilly
Dash and Lilly is a 1999 Emmy and Golden Globe Award-nominated biographical television film about writers Dashiell Hammett and Lillian Hellman.

 The film was directed by actress Kathy Bates and written by Jerrold L. Ludwig.

 It stars Sam Shepard and Judy Davis.
</item 14>

<item 15>
Rick Ray
Rick Ray is an American filmmaker best known for his 2006 documentary film 10 Questions for the Dalai Lama which he wrote, filmed and directed.

 His documentary "Lynching Charlie Lynch", about the trials of former medical marijuana dispensary owner Charles C. Lynch, premiered at the 2011 San Luis Obispo
International Film Festival on March 9.
</item 15>

<item 16>
Brian Ralston
Brian Ralston (born April 12, 1974) is a composer and musician living in Los Angeles.

 Ralston is a graduate of the University of Arizona and the USC Thornton School of Music Scoring for Motion Pictures and Television program.

 Brian's latest film is the 2017 drama Rose starring Cybill Shepherd, James Brolin and Pam Grier.

 In 2012 he scored the 20th Century Fox inspirational sports film Crooked Arrows, starring Brandon Routh, directed by Steve Rash.

 He has also composed music for the television series "Angel" (Season 4) and scores to the theatrical motion pictures "9/Tenths", directed by Bob Degus
("Pleasantville") starring Gabrielle Anwar, Henry Ian Cusick and Dave Ortiz, the Magnolia Pictures teen heist movie Graduation directed by Mike Mayer and
starring Adam Arkin, Shannon Lucio, Chris Marquette, Riley Smith and Chris Lowell, and the dramatic feature Don't Fade Away directed by Luke Kasdan, starring
Beau Bridges, Mischa Barton and Ryan Kwanten.
</item 16>

<item 17>
James Dooley (composer)
James Michael "Jim" Dooley (born August 22, 1976 in New York City, New York) is an American film score composer.

 Dooley studied music at New York University, majoring in music composition.

 After finishing the university he moved to Los Angeles, where he studied music with prolific film score composers Christopher Young, Elmer Bernstein and
Leonard Rosenman.

 In 1999, he started working for Hans Zimmer as his chief technical assistant.

 He works in Santa Monica, in Hans Zimmer's film music studio Remote Control Productions (formerly "Media Ventures").

 He composed, arranged, and orchestrated music for films like "" and "The Da Vinci Code".

 He also composed music for "inFAMOUS 2", the Epic Mickey series and worked with Celldweller and Tarja Turunen.

 He released his debut album, "Veiled Nation", in 2013.
</item 17>

<item 18>
List of accolades received by Selma (film)
"Selma" is a 2014 American historical drama film directed by Ava DuVernay, and produced by Dede Gardner, Jeremy Kleiner, Christian Colson, and Oprah Winfrey.

 The screenplay was written by Paul Webb.

 The film follows the events leading up to and during the Selma to Montgomery marches, and the resulting establishment of the Voting Rights Act of 1965 which
prohibited racial discrimination in voting in the United States.

 The film stars David Oyelowo as civil rights activist Martin Luther King Jr., Tom Wilkinson as President Lyndon B. Johnson, and Tim Roth as Governor of Alabama
George Wallace.

 Carmen Ejogo, Dylan Baker, Wendell Pierce, Common, and Winfrey feature in supporting roles.
</item 18>

<item 19>
Lovelace (film)
Lovelace is a 2013 American biographical drama film about porn actress Linda Boreman, better known as Linda Lovelace, star of "Deep Throat", a seminal 1972 film
at the forefront of the Golden Age of Porn.

 "Lovelace" covers her life from age 20 to 32.

 Directed by Rob Epstein and Jeffrey Friedman, the film was written by Andy Bellin and stars Amanda Seyfried, Peter Sarsgaard, Sharon Stone, Adam Brody, James
Franco, Chloë Sevigny, and Juno Temple.

 The film had its world premiere on January 22, 2013, at the 2013 Sundance Film Festival and opened in a U.S. limited release on August 9, 2013.
</item 19>

<item 20>
The Wolf of Wall Street (2013 film)
The film marks the director's fifth collaboration with DiCaprio, after "Gangs of New York" (2002), "The Aviator" (2004), "The Departed" (2006) and "Shutter
Island" (2010), as well as his second collaboration with Winter after the television series "Boardwalk Empire" (2010–14).
</item 20>
=== END ITEM id=b2843aaf066e5ff3 ===

=== ITEM id=63ba7b84aaf0f38f ===
Gold sentences and facts:
Sentence 0: Network officials , concerned for the show 's future , turned to Tim Russert , the network 's Washington , D.C. , bureau chief . He took over as moderator of Meet the Press on December 8 , 1991 , and remained with the program until his death on June 13 , 2008 , becoming the longest serving moderator in the program 's history .
  Fact 0.0: Network officials were concerned for the show's future.
  Fact 0.1: Network officials turned to Tim Russert.
  Fact 0.2: Tim Russert was the network's Washington, D.C., bureau chief.
  Fact 0.3: Tim Russert took over as moderator of Meet the Press on December 8, 1991.
  Fact 0.4: Tim Russert remained with Meet the Press until his death on June 13, 2008.
  Fact 0.5: Tim Russert became the longest serving moderator in the history of Meet the Press.
Sentence 1: Martha Rountree 1947 -- 1953 Ned Brooks 1953 -- 1965 Lawrence E. Spivak 1966 -- 1975 Bill Monroe 1975 -- 1984 Roger Mudd and Marvin Kalb ( co-moderators ) 1984 -- 1985 Marvin Kalb 1985 -- 1987 Chris Wallace 1987 -- 1988 Garrick Utley 1989 -- 1991 Tim Russert 1991 -- 2008 Tom Brokaw 2008 David Gregory 2008 -- 2014 Chuck Todd 2014 -- present
  Fact 1.0: Martha Rountree was moderator from 1947 to 1953.
  Fact 1.1: Ned Brooks was moderator from 1953 to 1965.
  Fact 1.2: Lawrence E. Spivak was moderator from 1966 to 1975.
  Fact 1.3: Bill Monroe was moderator from 1975 to 1984.
  Fact 1.4: Roger Mudd and Marvin Kalb were co-moderators from 1984 to 1985.
  Fact 1.5: Marvin Kalb was moderator from 1985 to 1987.
  Fact 1.6: Chris Wallace was moderator from 1987 to 1988.
  Fact 1.7: Garrick Utley was moderator from 1989 to 1991.
  Fact 1.8: Tim Russert was moderator from 1991 to 2008.
  Fact 1.9: Tom Brokaw was moderator in 2008.
  Fact 1.10: David Gregory was moderator from 2008 to 2014.
  Fact 1.11: Chuck Todd has been moderator since 2014.

Retrieved items:
<item 1>
Meet the Press
Lauer ( co -- anchor ) Savannah Guthrie ( co -- anchor ) Al Roker ( weather anchor ) Carson Daly ( orange room anchor ) Hoda Kotb ( co-anchor and fourth hour co
-- host ) Kathie Lee Gifford ( fourth hour co -- host ) Megyn Kelly ( host of Megyn Kelly Today ) Natalie Morales ( west coast anchor ) Weekend Today Sheinelle
Jones ( Saturday co-anchor ) Craig Melvin ( Saturday co-anchor ) Willie Geist ( Sunday anchor ) Dylan Dreyer ( weather anchor ) Early Today Frances Rivera (
anchor ) Bill Karins ( weather ) Meet the Press Chuck Todd ( moderator ) Andrea Mitchell ( substitute moderator ) Dateline Lester Holt ( anchor ) Andrea Canning
Hoda Kotb Josh Mankiewicz Natalie Morales Keith Morrison Dennis Murphy Maria Shriver Kate Snow Chief correspondents Rehema Ellis ( chief education correspondent
) Richard Engel ( chief foreign correspondent ) Savannah Guthrie ( chief legal correspondent ) Hallie Jackson ( chief White House correspondent ) Bill Karins (
chief meteorologist ) Andrea Mitchell ( chief foreign affairs correspondent ) Bill Neely ( chief global correspondent ) Anne Thompson ( chief environmental
affairs correspondent ) Chuck Todd ( political director ) Pete Williams ( chief justice correspondent ) Senior correspondents Cynthia
</item 1>

<item 2>
Meet the Press
Bureau Chief and was given `` executive oversight '' of Meet the Press . Interim Brokaw era ( edit ) NBC Nightly News anchor Brian Williams acted as moderator
of the first show following the June 15 tribute to Russert , with the same guests and subject matter that Russert was planning for when he died . Following
Russert 's death , Tom Brokaw was named the interim moderator through the 2008 general elections . Brokaw followed Russert 's tradition by signing off with ``
We 'll be back next Sunday because if it 's Sunday , it 's Meet the Press '' ( a sign - off that would continue to be used by his successors as moderator ) . In
September of that year , the show was presented with limited commercial interruption . On August 10 , David Gregory moderated the panel discussion during the
second half - hour of the broadcast , while Brokaw anchored the first half - hour from the site of the Summer Olympics in Beijing . The following week on August
17 , he moderated the entire broadcast .
</item 2>

<item 3>
Meet the Press
Archived from the original on 2007 - 11 - 21 . ^ Jump up to : `` Martha Rountree : Radio / Television Producer , Writer , Host '' . shemadeit.org . Paley Center
for Media . Archived from the original on 2016 - 03 - 04 . Jump up ^ `` Meet the Press - Crdits '' . NBCUniversal . Retrieved July 31 , 2017 . Jump up ^ `` The
Sounds of War '' . Slate. April 2003 . Jump up ^ `` Meet the Press : Cast & Details '' . TV Guide . Retrieved December 30 , 2008 . Jump up ^ `` About Meet The
Press '' . MSNBC.com . Retrieved December 30 , 2008 . ^ Jump up to : `` Meet the Press : U.S. Public Affairs / Interview '' . Museum of Broadcast Communications
. Archived from the original on September 25 , 2012 . ^ Jump up to : `` Chuck Todd Takes Helm of ' Meet the Press ' '' . NBC News .
</item 3>

<item 4>
Meet the Press
NBC management became uncertain as to the future direction of the program . A new set was introduced on May 2 , 2010 , featuring video screens and library -
style bookshelves ; David Gregory would preview the guests to be featured during each week 's broadcast using a large video screen . Different , modified intro
music was also introduced , with the Meet the Press theme music in a shorter `` modernized ( style ) ... the beginning repeated with drum beats '' ( see `` High
- definition broadcasting '' below for additional information ) . Transition to Todd ( edit ) U.S. President Barack Obama participates in an interview with Todd
in the Cabinet Room of the White House ; September 6 , 2014 . In response to declining viewership , rumors surfaced in August 2014 that Gregory would be
replaced as the program 's moderator . NBC News President Deborah Turness apparently had held discussions with Jon Stewart ( host of Comedy Central 's satirical
news program The Daily Show ) to replace Gregory , which Stewart later confirmed in a Rolling Stone interview , saying , `` My guess is they were casting as
wide and as weird a net as they could .
</item 4>

<item 5>
Meet the Press
First guest : James A. Farley , the former Postmaster General of the United States and former Democratic National Committee Chair . Whittaker Chambers states
Alger Hiss was a communist on August 27 , 1948 , radio broadcast , which leads to libel suit from Hiss , the Pumpkin Papers , and Justice 's indictment of Hiss
by December 1948 . First female guest : Elizabeth Bentley , a courier for a Communist spy ring , on September 12 , 1948 . An interview with Fidel Castro aired
April 19 , 1959 . Every U.S. President since John F. Kennedy has appeared on Meet the Press , although not necessarily during his presidency . Jimmy Carter used
his appearance on January 20 , 1980 , to announce the United States ' boycott of the 1980 Summer Olympics . Ronald Reagan appeared seven times before being
elected president , but did not appear during his presidency . Bill Clinton was the guest for the 50th anniversary broadcast on November 9 , 1997 . The February
8 , 2004 , interview with George W. Bush was conducted in the Oval Office at the White House .
</item 5>

<item 6>
Meet the Press
MSNBC.com . Retrieved June 22 , 2008 . Jump up ^ Mike Allen ( December 1 , 2008 ) . `` Gregory to host ' Meet the Press ' '' . Politico . Jump up ^ `` NBC 's '
Meet The Press ' hits historic lows in the final quarter of 2013 '' . Politico . Retrieved August 14 , 2014 . Jump up ^ Claire Atkinson ( December 21 , 2013 ) .
`` C staff irked as NBC News eyes cuts '' . New York Post . Retrieved December 23 , 2013 . Jump up ^ Mike Allen ( December 2 , 2008 ) . `` Gregory to host '
Meet the Press ' '' . Politico . Retrieved December 30 , 2008 . Jump up ^ Gabriel Sherman ( October 8 , 2014 ) . `` NBC Wanted to Hire Jon Stewart to Host Meet
the Press '' . New York Magazine Daily Intelligencer . Retrieved December 14 , 2014 . Jump up ^ Andy Greene ( October 30 , 2014 ) .
</item 6>

<item 7>
Meet the Press
The next week , Bill Monroe , previously a weekly panelist like Spivak had been years before , took over as moderator and stayed until June 2 , 1984 . For the
next seven and a half years , the program then went through a series of hosts as it struggled in the ratings against ABC 's This Week with David Brinkley .
Roger Mudd and Marvin Kalb , as co-moderators , followed Monroe for a year , followed by Chris Wallace ( who would later to go on to a much longer run as host
of the rival program Fox News Sunday ) from 1987 to 1988 . Garrick Utley , then hosting Weekend Today , concurrently hosted Meet the Press from 1989 through
December 1 , 1991 . All this occurred despite the increasing ratings of NBC News ' other programs ( and those of the network generally ) during that period .
The program originally aired at noon Eastern Time every Sunday , before moving to a 9 : 00 a.m. slot by the early 1990s . Under Russert ( edit ) Meet the Press
logo used from September 10 , 1995 to June 2008 .
</item 7>

<item 8>
Graph query row:
person: Tim Russert
work: Meet the Press
relationship: RELATED_TO
role: moderator
tenure: None
period: 1991 -- 2008
term: None
context: None
fact: None
</item 8>

<item 9>
Meet the Press
Meet the Press - Wikipedia Meet the Press Jump to : navigation , search This article is about the American public affairs program . For the Australian program ,
see Meet the Press ( Australian TV program ) . Meet the Press Genre Public affairs / news analysis program Created by Martha Rountree Lawrence E. Spivak
Directed by Rob Melick Presented by Chuck Todd ( for past moderators , see section ) Narrated by Fred Facey Bert Pence Dennis Haysbert Theme music composer John
Williams Opening theme `` The Pulse of Events '' ( fourth part of The Mission ) Country of origin United States Original language ( s ) English No. of seasons
70 No. of episodes 3,600 + ( weekly ) ( as of 2017 ) Production Executive producer ( s ) John Reiss Location ( s ) NBC News Washington Bureau , Washington ,
D.C.
</item 9>

<item 10>
Meet the Press
It originates from NBC 's bureau in Washington , D.C. The longevity of Meet the Press can be illustrated in consideration of the fact that the program debuted
during what was only the second official `` network television season '' for American television . One historical landmark of the program is that it was the
first on which a sitting U.S. President , Gerald Ford , appeared on a live television network news program , which occurred on the November 9 , 1975 broadcast .
The program has been hosted by 12 different moderators to date , beginning with creator Martha Rountree . The show 's moderator since 2014 is Chuck Todd , who
also serves as political director for NBC News . Currently , the hour - long program airs in most markets on Sundays at 9 : 00 a.m. live in the Eastern Time
Zone and on tape delay elsewhere . Meet the Press is also occasionally pre-empted due to network coverage of sports events held outside of the U.S. The program
is also rebroadcast on Sundays at 2 : 00 p.m. , and Mondays at 2 : 00 a.m. and sometimes 4 : 00 a.m.
</item 10>

<item 11>
Meet the Press
Camera setup Multi-camera Running time 30 minutes ( 1947 -- 1992 ) 52 minutes ( 1992 -- present ) Production company ( s ) NBC News Productions Release Original
network NBC Picture format 480i ( 4 : 3 SDTV ) ( 1947 -- 2010 ) 720p ( 4 : 3 SDTV ) ( 1996 -- 2010 ) 1080i ( 16 : 9 HDTV ) ( 2010 -- present ) Original release
November 6 , 1947 ( 1947 - 11 - 06 ) -- present External links Website www.nbcnews.com/meet-the-press Meet the Press is a weekly American television news /
interview program broadcast on NBC . It is the longest - running program in television history , though the current format bears little resemblance to the debut
episode on November 6 , 1947 . Meet the Press specializes in interviews with leaders in Washington , D.C. , across the country and even the world on issues of
politics , economics , foreign policy and other public affairs , along with panel discussions that provide opinions and analysis . It originates from NBC 's
bureau in Washington , D.C.
</item 11>

<item 12>
Meet the Press
affairs correspondent ) Chuck Todd ( political director ) Pete Williams ( chief justice correspondent ) Senior correspondents Cynthia McFadden ( senior legal &
investigative correspondent ) Special correspondents / anchors Tom Brokaw Martin Fletcher ( Tel Aviv ) Ben Fogle ( London ) Jenna Bush Hager Maria Shriver
Meredith Vieira Brian Williams ( MSNBC breaking news anchor ; NBC News fill - in breaking news anchor ) Correspondents Miguel Almaguer ( Universal City ) Peter
Alexander ( Washington , D.C. ) Ron Allen Lisa Bloom ( legal correspondent ) Jean Chatzky ( financial editor ) Andrea Canning Tom Costello ( Washington , D.C. )
Bob Dotson Dylan Dreyer ( weather ) Ronan Farrow Madelyn Fernstrom ( diet & health editor ) Joe Fryer ( Universal City ) Joelle Garguilo Stephanie Gosk Kasie
Hunt Hallie Jackson Chris Jansing ( MSNBC Senior National Correspondent ) Jinah Kim Jim Maceda ( London ) Craig Melvin Kelly O'Donnell ( Capitol Hill
Correspondent ) Morgan Radford Jacob Rascon Jeff Rossen ( national investigative correspondent ) Kerry Sanders ( Miami ) Janet Shamlian ( Texas ) Kate Snow
Harry Smith Jacob Soboroff Katy Tur ( New York ) Kristen Welker
</item 12>

<item 13>
Meet the Press
, '' and occasionally would ask panelists , `` How ' bout those Sabres ? '' if Buffalo 's NHL hockey team was doing well . Spoofs of the show featured in a
recurring sketch on Saturday Night Live often reflected his impromptu additions in support of the two professional sports franchises . By 2006 , Meet the Press
was the highest - rated program among the Sunday morning talk shows . Russert died on June 13 , 2008 , of a sudden coronary thrombosis ( caused by a cholesterol
plaque rupture ) . Former NBC Nightly News anchor Tom Brokaw hosted a special edition of Meet the Press dedicated to the life of Russert on June 15 , 2008 , in
which Russert 's chair was left empty as a tribute . Guest moderators ( edit ) Andrea Mitchell ( from August 15 , 2004 ) After Russert ( edit ) Mark Whitaker
was named by NBC News as the division 's Washington D.C. Bureau Chief and was given `` executive oversight '' of Meet the Press .
</item 13>

<item 14>
Meet the Press
This section , in the next two paragraphs , needs additional citations for verification . Please help improve this article by adding citations to reliable
sources . Unsourced material may be challenged and removed . ( September 2014 ) ( Learn how and when to remove this template message ) Meet the Press was
originally presented as a 30 - minute press conference with a single guest and a panel of questioners . Its first guest was James Farley , who served as
Postmaster General , Democratic National Committee chairman and campaign manager to Franklin Delano Roosevelt under the first two terms of the New Deal
Administration . Creator Rountree served as its first host , the program 's only female moderator to date . She stepped down on November 1 , 1953 , and was
succeeded by Ned Brooks , who remained as moderator until his retirement on December 26 , 1965 . Spivak became the moderator on January 1 , 1966 , moving up
from his role as a permanent panelist . He retired on November 9 , 1975 , on a special one - hour edition that featured , for the first time , a sitting
president , Gerald Ford , as guest .
</item 14>

<item 15>
Meet the Press
On May 2 , 2010 , Meet the Press became the last NBC News program to convert to high definition , and unveiled a new set consisting of large video screens
mostly used to display Washington scenery , satellite interview subjects and moderator and subject talking points , along with graphics produced for the format
. Moderators ( edit ) The following is the list of moderators for Meet the Press : Martha Rountree 1947 -- 1953 Ned Brooks 1953 -- 1965 Lawrence E. Spivak 1966
-- 1975 Bill Monroe 1975 -- 1984 Roger Mudd and Marvin Kalb ( co-moderators ) 1984 -- 1985 Marvin Kalb 1985 -- 1987 Chris Wallace 1987 -- 1988 Garrick Utley
1989 -- 1991 Tim Russert 1991 -- 2008 Tom Brokaw 2008 David Gregory 2008 -- 2014 Chuck Todd 2014 -- present On - remote broadcasts ( outside D.C. studios ) (
edit ) Date Location Event / Reason July 17 , 1988 Atlanta , Georgia 1988 Democratic National Convention August 14 , 1988 New Orleans ,
</item 15>

<item 16>
Meet the Press
The following week on August 17 , he moderated the entire broadcast . It was also reported on December 1 , 2008 , that the December 7 broadcast would be Brokaw
's last , with Gregory becoming the new permanent host the following Sunday . Under Gregory ( edit ) David Gregory began his tenure as moderator on December 14
, 2008 . Four days after Gregory 's first regular broadcast , on December 18 , NBC News political director Chuck Todd was named contributing editor of Meet the
Press . Throughout Gregory 's tenure as moderator , Meet the Press experienced significant ratings declines . In the final three months of 2013 , the program
placed third among the Sunday morning talk shows in total viewership , behind CBS 's Face the Nation and ABC 's This Week for the first time since 1992 ; it
also experienced the lowest ratings in the show 's entire history among the key 25 - to - 54 age viewing demographic during this period . NBC management became
uncertain as to the future direction of the program .
</item 16>

<item 17>
Meet the Press
Russert interviews General Peter Pace in 2006 . Network officials , concerned for the show 's future , turned to Tim Russert , the network 's Washington , D.C.
, bureau chief . He took over as moderator of Meet the Press on December 8 , 1991 , and remained with the program until his death on June 13 , 2008 , becoming
the longest serving moderator in the program 's history . Under Russert , the program was expanded to one hour and became less of a televised press conference ,
focusing more on Russert 's questions and comments ; Russert also engaged in longer in - depth interviews and hosted panels of experts to discuss the topics
featured in that week 's broadcast . Russert signed off each edition by saying , `` That 's all for today . We 'll be back next week . If it 's Sunday , it 's
Meet the Press . '' During the professional football season , Russert , a native of Buffalo , New York , and an avid fan of the Buffalo Bills , sometimes added
, `` Go Bills ! , '' and occasionally would ask panelists , `` How ' bout those Sabres ? ''
</item 17>

<item 18>
Meet the Press
studios ) 3.2 Notable guests and events 4 Distribution 5 See also 6 References and footnotes 7 External links Format ( edit ) The program 's format consists of
an extended one - on - one interview with the host , and is sometimes followed by a roundtable discussion or one - on - two interview with figures in
adversarial positions , either Congressional members from opposite sides of the aisle or political commentators . Originally a half - hour program for most of
its history , the show expanded to 60 minutes starting with the September 20 , 1992 , broadcast . The program also features in - depth examinations of facts
behind political and general news stories ( particularly as part of a segment called the `` Data Download '' , introduced after Chuck Todd assumed duties as
moderator , which is conducted on a touchscreen within the main set . History ( edit ) Meet the Press set , November 1975 . On this broadcast , a sitting
American president ( Gerald Ford ) was , for the first time , a guest on a live television network news program .
</item 18>

<item 19>
Meet the Press
I 'm sure part of them was thinking , ' Why do n't we just make it a variety show ? ' '' On August 14 , 2014 , Turness announced that Chuck Todd , NBC 's chief
White House correspondent , would take over the role of moderator on September 7 , 2014 . Meet the Press Daily ( edit ) On September 28 , 2015 , Meet the Press
Daily , hosted by Chuck Todd , debuted on MSNBC . High - definition Broadcasting ( edit ) The set utilized from March 17 , 1996 , to April 25 , 2010 , had been
designed as an experimental set for high - definition broadcasting ; several editions of the program ( including the first broadcast of a regular series on a
major television network in HD ) had aired in the format in the 1990s over experimental HD station WHD - TV in Washington , D.C. Despite this , the program
continued to be transmitted in 480i standard definition over the NBC network itself .
</item 19>

<item 20>
Meet the Press
Meet the Press began on radio on the Mutual Broadcasting System in 1945 as American Mercury Presents : Meet the Press , a program to promote The American
Mercury , a magazine that Lawrence E. Spivak purchased in 1935 . Before the program aired , Spivak asked journalist Martha Rountree , who had worked in radio
and had been employed by Spivak as a roving editor for the magazine , to critique the plans for the new radio show . Based on her advice , Rountree created a
new radio program that she called The American Mercury , on October 5 , 1945 . On November 6 , 1947 , while still on the Mutual Broadcasting System , the
television rights to the program were purchased by General Foods which began to air the show on the NBC television network with the title shortened to simply
Meet the Press ; the radio version also adopted the new name . Although some sources credit Spivak with the program 's creation , Rountree developed the idea on
her own , and Spivak joined as co-producer and business partner in the enterprise after the show had already debuted . This section , in the next two paragraphs
, needs additional citations for verification .
</item 20>
=== END ITEM id=63ba7b84aaf0f38f ===
