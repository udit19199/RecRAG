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

This file has 5 items.

=== ITEM id=4d25798b75a3ef93 ===
Gold sentences and facts:
Sentence 0: In the American League, the New York Yankees have played in 40 World Series and won 27, the Philadelphia / Kansas City / Oakland Athletics have played in 14 and won 9, and the Boston Red Sox have played in 12 and won 8, including the first World Series. In the National League, the St. Louis Cardinals have appeared in 19 and won 11, the New York / San Francisco Giants have played in 20 and won 8, the Brooklyn / Los Angeles Dodgers have appeared in 19 and won 6, and the Cincinnati Reds have appeared in 9 and won 5.
  Fact 0.0: In the American League, the New York Yankees have played in 40 World Series and won 27.
  Fact 0.1: In the American League, the Philadelphia / Kansas City / Oakland Athletics have played in 14 World Series and won 9.
  Fact 0.2: In the American League, the Boston Red Sox have played in 12 World Series and won 8, including the first World Series.
  Fact 0.3: In the National League, the St. Louis Cardinals have appeared in 19 World Series and won 11.
  Fact 0.4: In the National League, the New York / San Francisco Giants have played in 20 World Series and won 8.
  Fact 0.5: In the National League, the Brooklyn / Los Angeles Dodgers have appeared in 19 World Series and won 6.
  Fact 0.6: In the National League, the Cincinnati Reds have appeared in 9 World Series and won 5.
Sentence 1: MVP voting takes place before the postseason, but the results are not announced until after the World Series. The BBWAA began by polling three writers in each league city in 1938, reducing that number to two per league city in 1961. The BBWAA does not offer a clear - cut definition of what ``most valuable ''means, instead leaving the judgment to the individual voters.
  Fact 1.0: MVP voting takes place before the postseason.
  Fact 1.1: MVP results are not announced until after the World Series.
  Fact 1.2: The BBWAA began polling three writers in each league city in 1938.
  Fact 1.3: The BBWAA reduced the number of writers polled to two per league city in 1961.
  Fact 1.4: The BBWAA does not offer a clear-cut definition of what 'most valuable' means.
  Fact 1.5: The BBWAA leaves the judgment of what 'most valuable' means to the individual voters.
Sentence 2: Other legendary home run hitters include Jimmie Foxx, Mel Ott, Ted Williams, Mickey Mantle (who on September 10, 1960, mythically hit ``the longest home run ever ''at an estimated distance of 643 feet (196 m), although this was measured after the ball stopped rolling), Reggie Jackson, Harmon Killebrew, Ernie Banks, Mike Schmidt, Dave Kingman, Sammy Sosa (who hit 60 or more home runs in a season 3 times), Ken Griffey, Jr. and Eddie Mathews. In 1987, Joey Meyer of the Denver Zephyrs hit the longest verifiable home run in professional baseball history. The home run was measured at a distance of 582 feet (177 m) and was hit inside Denver's Mile High Stadium. Major League Baseball's longest verifiable home run distance is about 575 feet (175 m), by Babe Ruth, to straightaway center field at Tiger Stadium (then called Navin Field and before the double - deck), which landed nearly across the intersection of Trumbull and Cherry.
  Fact 2.0: Other legendary home run hitters include Jimmie Foxx.
  Fact 2.1: Other legendary home run hitters include Mel Ott.
  Fact 2.2: Other legendary home run hitters include Ted Williams.
  Fact 2.3: Other legendary home run hitters include Mickey Mantle.
  Fact 2.4: Other legendary home run hitters include Reggie Jackson.
  Fact 2.5: Other legendary home run hitters include Harmon Killebrew.
  Fact 2.6: Other legendary home run hitters include Ernie Banks.
  Fact 2.7: Other legendary home run hitters include Mike Schmidt.
  Fact 2.8: Other legendary home run hitters include Dave Kingman.
  Fact 2.9: Other legendary home run hitters include Sammy Sosa.
  Fact 2.10: Other legendary home run hitters include Ken Griffey, Jr.
  Fact 2.11: Other legendary home run hitters include Eddie Mathews.
  Fact 2.12: Mickey Mantle mythically hit 'the longest home run ever' on September 10, 1960.
  Fact 2.13: Mickey Mantle's mythical home run was at an estimated distance of 643 feet (196 m).
  Fact 2.14: The 643-foot distance of Mickey Mantle's home run was measured after the ball stopped rolling.
  Fact 2.15: Sammy Sosa hit 60 or more home runs in a season 3 times.
  Fact 2.16: In 1987, Joey Meyer of the Denver Zephyrs hit the longest verifiable home run in professional baseball history.
  Fact 2.17: Joey Meyer's home run was measured at a distance of 582 feet (177 m).
  Fact 2.18: Joey Meyer's home run was hit inside Denver's Mile High Stadium.
  Fact 2.19: Major League Baseball's longest verifiable home run distance is about 575 feet (175 m).
  Fact 2.20: The 575-foot home run was hit by Babe Ruth.
  Fact 2.21: Babe Ruth's 575-foot home run was hit to straightaway center field at Tiger Stadium.
  Fact 2.22: Tiger Stadium was then called Navin Field and was before the double-deck.
  Fact 2.23: Babe Ruth's 575-foot home run landed nearly across the intersection of Trumbull and Cherry.
Sentence 3: The New York Yankees are an American professional baseball team based in the New York City borough of the Bronx. The Yankees compete in Major League Baseball (MLB) as a member club of the American League (AL) East division. They are one of two major league clubs based in New York City; the other club is the National League (NL)'s New York Mets. In the season, the club began play in the AL as the Baltimore Orioles (no relation to the modern Baltimore Orioles). Frank Farrell and Bill Devery purchased the franchise that had ceased operations and moved it to New York City, renaming the club the New York Highlanders. The Highlanders were officially renamed the Yankees in .
  Fact 3.0: The New York Yankees are an American professional baseball team based in the Bronx, a borough of New York City.
  Fact 3.1: The Yankees compete in Major League Baseball (MLB) as a member club of the American League (AL) East division.
  Fact 3.2: The Yankees are one of two major league clubs based in New York City.
  Fact 3.3: The other New York City major league club is the National League (NL)'s New York Mets.
  Fact 3.4: In the season, the club began play in the AL as the Baltimore Orioles.
  Fact 3.5: The early Baltimore Orioles were not related to the modern Baltimore Orioles.
  Fact 3.6: Frank Farrell and Bill Devery purchased the franchise that had ceased operations.
  Fact 3.7: Frank Farrell and Bill Devery moved the franchise to New York City.
  Fact 3.8: Frank Farrell and Bill Devery renamed the club the New York Highlanders.
  Fact 3.9: The Highlanders were officially renamed the Yankees.

Retrieved items:
<item 1>
Major League Baseball All-Star Game Most Valuable Player Award
and Ken Griffey Jr.), and another were brothers (Roberto Alomar and Sandy Alomar, Jr.). Mike Trout of the Los Angeles Angels of Anaheim became the first player
ever to win the MVP award in back - to - back years in the 86 - year history of the MLB All - Star Game when he accomplished the feat in both 2014 and 2015.
Alex Bregman of the Houston Astros is the most recent MLB All - Star Game MVP, winning the award in 2018. Only six players have won the MVP award in the only
All - Star Game in which they appeared; LaMarr Hoyt, Bo Jackson, J.D. Drew, Melky Cabrera, Eric Hosmer, and Alex Bregman.
</item 1>

<item 2>
Home run
Other legendary home run hitters include Jimmie Foxx, Mel Ott, Ted Williams, Mickey Mantle (who on September 10, 1960, mythically hit ``the longest home run
ever ''at an estimated distance of 643 feet (196 m), although this was measured after the ball stopped rolling), Reggie Jackson, Harmon Killebrew, Ernie Banks,
Mike Schmidt, Dave Kingman, Sammy Sosa (who hit 60 or more home runs in a season 3 times), Ken Griffey, Jr. and Eddie Mathews. In 1987, Joey Meyer of the Denver
Zephyrs hit the longest verifiable home run in professional baseball history. The home run was measured at a distance of 582 feet (177 m) and was hit inside
Denver's Mile High Stadium. Major League Baseball's longest verifiable home run distance is about 575 feet (175 m), by Babe Ruth, to straightaway center field
at Tiger Stadium (then called Navin Field and before the double - deck), which landed nearly across the intersection of Trumbull and Cherry.
</item 2>

<item 3>
List of Major League Baseball single-game grand slam leaders
Every team which had a player hit two grand slams won their milestone games. These games have resulted in other single - game MLB records being set due to the
extreme offensive performance. Lazzeri, for example, proceeded to hit a third home run in the game and finished with a total of eleven runs batted in, an
American League record. Fernando Tatís became the only player to hit two grand slams in the same inning, when he attained the milestone, slugging two in the
third inning for the St. Louis Cardinals on April 23, 1999. In achieving the feat, he also set a new major league record with eight runs batted in a single
inning.
</item 3>

<item 4>
Los Angeles Dodgers
The Dodgers as a franchise have won six World Series titles and 22 National League pennants. 11 NL MVP award winners have played for the Dodgers, winning a
total of 13 MVP Awards, Eight Cy Young Award winners have pitched for the Dodgers, winning a total of twelve Cy Young Awards. The team has also produced 18
Rookie of the Year Award winners, twice as many as the next closest team, including four consecutive from 1979 to 1982 and five consecutive from 1992 to 1996.
</item 4>

<item 5>
NBA Most Valuable Player Award
The National Basketball Association Most Valuable Player (MVP) is an annual National Basketball Association (NBA) award given since the 1955 -- 56 season to the
best performing player of the regular season. The winner receives the Maurice Podoloff Trophy, which is named in honor of the first commissioner (then
president) of the NBA, who served from 1946 until 1963. Until the 1979 -- 80 season, the MVP was selected by a vote of NBA players. Since the 1980 -- 81 season,
the award is decided by a panel of sportswriters and broadcasters throughout the United States and Canada, each of whom casts a vote for first to fifth place
selections. Each first - place vote is worth 10 points; each second - place vote is worth seven; each third - place vote is worth five, fourth - place is worth
three and fifth - place is worth one. Starting from 2010, one ballot was cast by fans through online voting. The player with the highest point total wins the
award. As of June 2017, the current holder of the award is Russell Westbrook of the Oklahoma City Thunder.
</item 5>

<item 6>
Willie Mays
Mays won two National League (NL) Most Valuable Player (MVP) awards, ended his career with 660 home runs - third at the time of his retirement and currently
fifth all - time - and won a record - tying 12 Gold Glove awards beginning in 1957, when the award was introduced.
</item 6>

<item 7>
50 home run club
In Major League Baseball (MLB), the 50 home run club is the group of batters who have hit 50 or more home runs in a single season. Babe Ruth was the first to
achieve this, doing so in 1920. By reaching the milestone, he also became the first player to hit 30 and then 40 home runs in a single - season, breaking his
own record of 29 from the 1919 season. Ruth subsequently became the first player to reach the 50 home run club on four occasions, repeating the achievement in
1921, 1927 and 1928. He remained the only player to accomplish this until Mark McGwire and Sammy Sosa matched his feat in 1999 and 2001, respectively, thus
becoming the only players to achieve four consecutive 50 home run seasons. Barry Bonds hit the most home runs to join the club, collecting 73 in 2001. The most
recent player to reach the milestone is Giancarlo Stanton.
</item 7>

<item 8>
Major League Baseball schedule
The Major League Baseball (MLB) season schedule consists of 162 games for each of the 30 teams in the American League (AL) and National League (NL), played over
approximately six months -- a total of 2,430 games, plus the postseason. The regular season runs from late March / early April to late September / early
October, followed by the postseason which can run to early November. The season begins with the official Opening Day, and, as of 2018, runs 261⁄2 weeks through
the last Sunday of September or first Sunday of October. One or more International Opener games may be scheduled outside the United States before the official
Opening Day. It is possible for a given team to play a maximum of 20 games in the postseason in a given year, provided the team is a wild card and advances to
each of the Division Series, Championship Series, and World Series with each series going the distance (5 games in the Division Series, 7 games in the League
Championship Series / World Series).
</item 8>

<item 9>
World Series Most Valuable Player Award
Willie Mays World Series MVP Award George Springer, 2017 World Series MVP Given for Annual Most Valuable Player of the World Series Country United States
Presented by Major League Baseball History First award 1955 Most recent George Springer, 2017 Houston Astros
</item 9>

<item 10>
Chicago Cubs
In June, 1998 Sammy Sosa exploded into the pursuit of Roger Maris' home run record. Sosa had 13 home runs entering the month, representing less than half of
Mark McGwire's total. Sosa had his first of four multi-home run games that month on June 1, and went on to break Rudy York's record with 20 home runs in the
month, a record that still stands. By the end of his historic month, the outfielder's 33 home runs tied him with Ken Griffey, Jr. and left him only four behind
McGwire's 37. Sosa finished with 66 and won the NL MVP Award.
</item 10>

<item 11>
List of Major League Baseball longest winning streaks
The 1916 New York Giants hold the record for the longest unbeaten streak in MLB history at 26, with a tie in - between the 14th and 15th win. The record for the
longest winning streak by an American League team is held by the 2017 Cleveland Indians at 22. The Chicago Cubs franchise has won 21 games twice, once in 1880
when they were the Chicago White Stockings and once in 1935.
</item 11>

<item 12>
Major League Baseball Most Valuable Player Award
MVP voting takes place before the postseason, but the results are not announced until after the World Series. The BBWAA began by polling three writers in each
league city in 1938, reducing that number to two per league city in 1961. The BBWAA does not offer a clear - cut definition of what ``most valuable ''means,
instead leaving the judgment to the individual voters.
</item 12>

<item 13>
List of Major League Baseball single-game home run leaders
Writers of Sporting News described hitting four home runs in a single Major League Baseball (MLB) game as ``baseball's greatest single - game accomplishment ''.
Eighteen players have accomplished the feat to date, the most recent being J.D. Martinez of the Arizona Diamondbacks on September 4, 2017 against the Los
Angeles Dodgers. No player has done this more than once in his career and no player has ever hit more than four in a game. Bobby Lowe was the first to hit four
home runs in a single game, doing so on May 30, 1894. Fans were reportedly so excited that they threw $160 in silver coins ($4,400 today) onto the field after
his fourth home run.
</item 13>

<item 14>
Winning streak
The longest winning streak in Major League Baseball that does not include a tie is 22 games, achieved by the Cleveland Indians in 2017, which is also the
longest winning streak in the American League. The National League record for consecutive wins without a tie is 21 games, by the 1935 Chicago Cubs.
</item 14>

<item 15>
Los Angeles Dodgers
The Dodgers as a franchise have won six World Series titles and 21 National League pennants. 11 NL MVP award winners have played for the Dodgers, winning a
total of 13 MVP Awards, Eight Cy Young Award winners have pitched for the Dodgers, winning a total of twelve Cy Young Awards. The team has also produced 17
Rookie of the Year Award winners, including four consecutive from 1979 to 1982 and five consecutive from 1992 to 1996.
</item 15>

<item 16>
List of Major League Baseball career home run leaders
Barry Bonds holds the Major League Baseball home run record with 762. He passed Hank Aaron, who is currently second with 755, on August 7, 2007. The only other
player to have hit 700 or more is Babe Ruth with 714. Alex Rodriguez (696), Willie Mays (660), Ken Griffey, Jr. (630), Albert Pujols (626), Jim Thome (612), and
Sammy Sosa (609) are the only other players to have hit 600 or more.
</item 16>

<item 17>
Major League Baseball All-Star Game Most Valuable Player Award
As of 2018, NL players have won the award 27 times (including one award shared by two players), and American League (AL) players have won 30 times. Baltimore
Orioles players have won the most awards for a single franchise (with six); players from the Cincinnati Reds, Los Angeles Dodgers and San Francisco Giants are
tied for the most in the NL with five each. Five players have won the award twice: Willie Mays (1963, 1968), Steve Garvey (1974, 1978), Gary Carter (1981,
1984), Cal Ripken, Jr. (1991, 2001), and Mike Trout (2014, 2015). The award has been shared by multiple players once; Bill Madlock and Jon Matlack shared the
award in 1975. Two players have won the award for a game in which their league lost: Brooks Robinson in 1966 and Carl Yastrzemski in 1970. One pair of awardees
were father and son (Ken Griffey Sr. and Ken Griffey Jr.
</item 17>

<item 18>
List of Major League Baseball single-game hits leaders
43 different players have recorded at least six hits in an extra-inning Major League Baseball (MLB) game to date. Only Jimmie Foxx has accomplished the feat
more than once in his career and no player has ever amassed more than nine hits in a game, with Johnny Burnett holding that distinction. Kirby Puckett is the
only player to collect six hits in both a nine - inning and an extra-inning game.
</item 18>

<item 19>
List of Major League Baseball All-Star Games
Eighty - nine Major League Baseball All - Star Games have been played since the inaugural one in 1933. The American League (AL) leads the series with 44
victories; two games ended in ties. The National League (NL) has the longest winning streak of 11 games from 1972 -- 1982; the AL held a 13 - game unbeaten
streak from 1997 -- 2009 (including a tie in 2002). The AL previously dominated from 1933 to 1949, winning 12 of the first 16. The NL dominated from 1950 to
1987, winning 33 of 42 with 1 tie, including a stretch from 1963 to 1982 when they won 19 of 20. Since 1988 the AL has dominated, winning 24 of 31 with one tie.
In 2018 the AL took their first lead in the series since 1963.
</item 19>

<item 20>
List of Major League Baseball career home run leaders
Barry Bonds holds the Major League Baseball home run record with 762. He passed Hank Aaron, who is currently second with 755, on August 7, 2007. The only other
player to have hit 700 or more is Babe Ruth with 714. Alex Rodriguez (696), Willie Mays (660), Ken Griffey, Jr. (630), Albert Pujols (613), Jim Thome (612), and
Sammy Sosa (609) are the only other players to have hit 600 or more.
</item 20>
=== END ITEM id=4d25798b75a3ef93 ===

=== ITEM id=30679f56c7f78d21 ===
Gold sentences and facts:
Sentence 0: Alluvial was sired by U.S. Racing Hall of Fame inductee Buckpasser, who in turn was sired by the 1953 United States Horse of the Year, Tom Fool, out of the Hill Prince mare Bayou. Alluvial was a half-sister, through Bayou, to the graded stakes race winning filly Batteur, who won the Santa Monica Handicap, Santa Margarita Handicap, Santa Maria Handicap, and Santa Barbara Handicap, as well as the New York Handicap.
  Fact 0.0: Alluvial was sired by U.S. Racing Hall of Fame inductee Buckpasser.
  Fact 0.1: Buckpasser was sired by Tom Fool.
  Fact 0.2: Tom Fool was the 1953 United States Horse of the Year.
  Fact 0.3: Buckpasser was out of the Hill Prince mare Bayou.
  Fact 0.4: Alluvial was a half-sister, through Bayou, to the graded stakes race winning filly Batteur.
  Fact 0.5: Batteur won the Santa Monica Handicap, Santa Margarita Handicap, Santa Maria Handicap, and Santa Barbara Handicap.
  Fact 0.6: Batteur won the New York Handicap.
Sentence 1: Immaculately bred, Tompion was the son of the Hall of Fame horse Tom Fool. His damsire was Count Fleet, the 1943 U.S. Triple Crown champion. During his racing career he was owned by Cornelius Vanderbilt Whitney and trained by Robert L. Wheeler.
  Fact 1.0: Tompion was immaculately bred.
  Fact 1.1: Tompion was the son of the Hall of Fame horse Tom Fool.
  Fact 1.2: Tompion's damsire was Count Fleet.
  Fact 1.3: Count Fleet was the 1943 U.S. Triple Crown champion.
  Fact 1.4: During his racing career, Tompion was owned by Cornelius Vanderbilt Whitney.
  Fact 1.5: During his racing career, Tompion was trained by Robert L. Wheeler.

Retrieved items:
<item 1>
Tom Browne (trumpeter)
Tom Browne (born October 30, 1954 in Queens, New York, United States) is an American jazz trumpeter, who rose to prominence first through his early work with
Sonny Fortune, and scored two major hits in 1980 and 1981: the No. 1 US "Billboard" R&B single "Funkin' for Jamaica (N.Y.)" and the No. 4 US R&B single, "Thighs
High (Grip Your Hips and Move)". Later in 1982 he released a minor hit called, "Fungi Mama (bebopafunkadiscolypso)" which was also recorded on the Arista record
label. It reached number 58 in the UK chart.
</item 1>

<item 2>
William Boleyn
Sir William Boleyn (1451 – 10 October 1505) was the son of Sir Geoffrey Boleyn, a wealthy mercer and Lord Mayor of London, and his wife, Anne Hoo. He was the
father of Thomas Boleyn, 1st Earl of Wiltshire, and the paternal grandfather of King Henry VIII's second Queen, Anne Boleyn.
</item 2>

<item 3>
Tom Hagen
Thomas ``Tom ''Hagen is a fictional character in Mario Puzo's novel Godfather and Francis Ford Coppola's films The Godfather and The Godfather Part II. He is
portrayed by Robert Duvall in the films.
</item 3>

<item 4>
Alluvial (horse)
Alluvial was sired by U.S. Racing Hall of Fame inductee Buckpasser, who in turn was sired by the 1953 United States Horse of the Year, Tom Fool, out of the Hill
Prince mare Bayou. Alluvial was a half-sister, through Bayou, to the graded stakes race winning filly Batteur, who won the Santa Monica Handicap, Santa
Margarita Handicap, Santa Maria Handicap, and Santa Barbara Handicap, as well as the New York Handicap.
</item 4>

<item 5>
Tompion
Immaculately bred, Tompion was the son of the Hall of Fame horse Tom Fool. His damsire was Count Fleet, the 1943 U.S. Triple Crown champion. During his racing
career he was owned by Cornelius Vanderbilt Whitney and trained by Robert L. Wheeler.
</item 5>

<item 6>
Arthur B. Hancock
Arthur Boyd Hancock (June 26, 1875 - April 1, 1957) was an American breeder of Thoroughbred racehorses who established the renowned Claiborne Farm in Paris,
Kentucky.
</item 6>

<item 7>
Gallant Fox
Gallant Fox, a bay horse with a white blaze, was foaled at Claiborne Farm in Paris, Kentucky, and was one of many leading American racehorses sired by the
French-bred stallion Sir Gallahad III. His dam was the mare Marguerite, who also produced Gallant Fox's full brother Fighting Fox, whose wins included the Grand
Union Hotel Stakes, the Wood Memorial Stakes, and the Carter Handicap. Owned by the Belair Stud of Collington, Maryland, Gallant Fox was trained by "Sunny Jim"
Fitzsimmons and ridden in his major victories by Earl Sande.
</item 7>

<item 8>
Donkey
A male donkey or ass is called a jack, a female a jenny or jennet; a young donkey is a foal. Jack donkeys are often used to mate with female horses to produce
mules; the biological ``reciprocal ''of a mule, from a stallion and jenny as its parents instead, is called a hinny.
</item 8>

<item 9>
Portrait of Lavinia Vecellio
Portrait of Lavinia Vecellio is a c.1545 portrait by Tiziano Vecellio (Titian) of his daughter Lavinia. This oil on wood painting is held in the Museo di
Capodimonte, Naples.
</item 9>

<item 10>
John, King of England
Henry II wanted to secure the southern borders of Aquitaine and decided to betroth his youngest son to Alais, the daughter and heiress of Humbert III of Savoy.
As part of this agreement John was promised the future inheritance of Savoy, Piedmont, Maurienne, and the other possessions of Count Humbert. For his part in
the potential marriage alliance, Henry II transferred the castles of Chinon, Loudun and Mirebeau into John's name; as John was only five years old his father
would continue to control them for practical purposes. Henry the Young King was unimpressed by this; although he had yet to be granted control of any castles in
his new kingdom, these were effectively his future property and had been given away without consultation. Alais made the trip over the Alps and joined Henry
II's court, but she died before marrying John, which left the prince once again without an inheritance.
</item 10>
=== END ITEM id=30679f56c7f78d21 ===

=== ITEM id=343dcaffa7d6044a ===
Gold sentences and facts:
Sentence 0: Forest Acres is a city in Richland County, South Carolina, United States. The population was 10,361 at the 2010 census. It is part of the Columbia, South Carolina, Metropolitan Statistical Area.
  Fact 0.0: Forest Acres is a city in Richland County, South Carolina, United States.
  Fact 0.1: The population of Forest Acres was 10,361 at the 2010 census.
  Fact 0.2: Forest Acres is part of the Columbia, South Carolina, Metropolitan Statistical Area.
Sentence 1: WWNQ is a radio station licensed to Forest Acres, South Carolina, serving the Columbia, South Carolina market. Owned by Midlands Media Group LLC, the station broadcasts a country music format branded as 94.3 The Dude.
  Fact 1.0: WWNQ is a radio station licensed to Forest Acres, South Carolina.
  Fact 1.1: WWNQ serves the Columbia, South Carolina market.
  Fact 1.2: WWNQ is owned by Midlands Media Group LLC.
  Fact 1.3: WWNQ broadcasts a country music format branded as 94.3 The Dude.
Sentence 2: Although the city lost the status of state capital to Columbia in 1786, Charleston became even more prosperous in the plantation-dominated economy of the post-Revolutionary years. The invention of the cotton gin in 1793 revolutionized the processing of this crop, making short-staple cotton profitable. It was more easily grown in the upland areas, and cotton quickly became South Carolina's major export commodity. The Piedmont region was developed into cotton plantations, to which the sea islands and Lowcountry were already devoted. Slaves were also the primary labor force within the city, working as domestics, artisans, market workers, and laborers.
  Fact 2.0: Although the city lost the status of state capital to Columbia in 1786, Charleston became even more prosperous in the plantation-dominated economy of the post-Revolutionary years.
  Fact 2.1: The invention of the cotton gin in 1793 revolutionized the processing of cotton.
  Fact 2.2: The cotton gin made short-staple cotton profitable.
  Fact 2.3: Short-staple cotton was more easily grown in the upland areas.
  Fact 2.4: Cotton quickly became South Carolina's major export commodity.
  Fact 2.5: The Piedmont region was developed into cotton plantations, to which the sea islands and Lowcountry were already devoted.
  Fact 2.6: Slaves were the primary labor force within Charleston.
  Fact 2.7: Slaves in Charleston worked as domestics, artisans, market workers, and laborers.
Sentence 3: The film was shot entirely on location in South Carolina, including Charleston, Rock Hill -- for many of the battle scenes, and Lowrys -- for the farm of Benjamin Martin, as well as nearby Fort Lawn. Other scenes were filmed at Mansfield Plantation, an antebellum rice plantation in Georgetown, Middleton Place in Charleston, South Carolina, at the Cistern Yard on the campus of College of Charleston, and Hightower Hall and Homestead House at Brattonsville, South Carolina, along with the grounds of the Brattonsville Plantation in McConnells, South Carolina. Producer Mark Gordon said the production team ``tried their best to be as authentic as possible ''because`` the backdrop was serious history,'' giving attention to details in period dress. Producer Dean Devlin and the film's costume designers examined actual Revolutionary War uniforms at the Smithsonian Institution prior to shooting.
  Fact 3.0: The film was shot entirely on location in South Carolina.
  Fact 3.1: Filming included Charleston.
  Fact 3.2: Filming included Rock Hill, used for many of the battle scenes.
  Fact 3.3: Filming included Lowrys, used for the farm of Benjamin Martin.
  Fact 3.4: Filming included nearby Fort Lawn.
  Fact 3.5: Other scenes were filmed at Mansfield Plantation, an antebellum rice plantation in Georgetown.
  Fact 3.6: Other scenes were filmed at Middleton Place in Charleston, South Carolina.
  Fact 3.7: Other scenes were filmed at the Cistern Yard on the campus of College of Charleston.
  Fact 3.8: Other scenes were filmed at Hightower Hall and Homestead House at Brattonsville, South Carolina.
  Fact 3.9: Other scenes were filmed at the grounds of the Brattonsville Plantation in McConnells, South Carolina.
  Fact 3.10: Producer Mark Gordon said the production team 'tried their best to be as authentic as possible' because the backdrop was serious history.
  Fact 3.11: Producer Mark Gordon said the production gave attention to details in period dress.
  Fact 3.12: Producer Dean Devlin and the film's costume designers examined actual Revolutionary War uniforms at the Smithsonian Institution prior to shooting.

Retrieved items:
<item 1>
Charleston, South Carolina
Charleston is the oldest and largest city in the U.S. state of South Carolina, the county seat of Charleston County, and the principal city in the Charleston --
North Charleston -- Summerville Metropolitan Statistical Area. The city lies just south of the geographical midpoint of South Carolina's coastline and is
located on Charleston Harbor, an inlet of the Atlantic Ocean formed by the confluence of the Ashley and Cooper rivers. Charleston had an estimated population of
134,385 in 2016. The estimated population of the Charleston metropolitan area, comprising Berkeley, Charleston, and Dorchester counties, was 761,155 residents
in 2016, the third - largest in the state and the 78th - largest metropolitan statistical area in the United States.
</item 1>

<item 2>
Richland County, South Carolina
The per capita income for the county was $25,805. About 10.0% of families and 14.5% of the population were below the poverty line, including 17.6% of those
under age 18 and 9.7% of those age 65 or over.
</item 2>

<item 3>
Charleston, South Carolina
Founded in 1670 as Charles Town in honor of King Charles II of England, Charleston adopted its present name in 1783. It moved to its present location on Oyster
Point in 1680 from a location on the west bank of the Ashley River known as Albemarle Point. By 1690, Charles Town was the fifth-largest city in North America,
and it remained among the 10 largest cities in the United States through the 1840 census. With a 2010 census population of 120,083  (and a 2014 estimate of
130,113), current trends put Charleston as the fastest-growing municipality in South Carolina. The population of the Charleston metropolitan area, comprising
Berkeley, Charleston, and Dorchester Counties, was counted by the 2014 estimate at 727,689 – the third-largest in the state – and the 78th-largest metropolitan
statistical area in the United States.
</item 3>

<item 4>
Williamsburg: the Story of a Patriot
Williamsburg: the Story of a Patriot, often called The Patriot, is an orientation film produced by Paramount Pictures and the Colonial Williamsburg Foundation
in 1957. It has the distinction of being the longest-running motion picture in history, having been shown continually in the Colonial Williamsburg Visitor
Center for over five decades. On September 20, 2002, it was seen by the 30 millionth viewer.
</item 4>

<item 5>
Charleston, South Carolina
Although the city lost the status of state capital to Columbia in 1786, Charleston became even more prosperous in the plantation-dominated economy of the
post-Revolutionary years. The invention of the cotton gin in 1793 revolutionized the processing of this crop, making short-staple cotton profitable. It was more
easily grown in the upland areas, and cotton quickly became South Carolina's major export commodity. The Piedmont region was developed into cotton plantations,
to which the sea islands and Lowcountry were already devoted. Slaves were also the primary labor force within the city, working as domestics, artisans, market
workers, and laborers.
</item 5>

<item 6>
Forest Acres, South Carolina
Forest Acres is a city in Richland County, South Carolina, United States. The population was 10,361 at the 2010 census. It is part of the Columbia, South
Carolina, Metropolitan Statistical Area.
</item 6>

<item 7>
Greenville County, South Carolina
Greenville County is a county located in the state of South Carolina, in the United States. As of the 2010 census, the population was 451,225, making it the
most populous county in the state. In 2017, the estimated population of the county was 506,837. Its county seat is Greenville. The county is also home to the
Greenville County School District, the largest school system in South Carolina. County government is headquartered at Greenville County Square.
</item 7>

<item 8>
Richland County, South Carolina
Those of Hispanic or Latino origin made up 4.8% of the population. In terms of ancestry, 9.6% were German, 8.6% were English, 7.6% were Irish, and 7.1% were
American.Of the 145,194 households, 32.9% had children under the age of 18 living with them, 39.6% were married couples living together, 17.7% had a female
householder with no husband present, 38.5% were non-families, and 30.2% of all households were made up of individuals. The average household size was 2.43 and
the average family size was 3.05. The median age was 32.6 years.The median income for a household in the county was $47,922 and the median income for a family
was $61,622. Males had a median income of $42,453 versus $34,012 for females. The per capita income for the county was $25,805.
</item 8>

<item 9>
The Patriot (2000 film)
The film was shot entirely on location in South Carolina, including Charleston, Rock Hill -- for many of the battle scenes, and Lowrys -- for the farm of
Benjamin Martin, as well as nearby Fort Lawn. Other scenes were filmed at Mansfield Plantation, an antebellum rice plantation in Georgetown, Middleton Place in
Charleston, South Carolina, at the Cistern Yard on the campus of College of Charleston, and Hightower Hall and Homestead House at Brattonsville, South Carolina,
along with the grounds of the Brattonsville Plantation in McConnells, South Carolina. Producer Mark Gordon said the production team ``tried their best to be as
authentic as possible ''because`` the backdrop was serious history,'' giving attention to details in period dress. Producer Dean Devlin and the film's costume
designers examined actual Revolutionary War uniforms at the Smithsonian Institution prior to shooting.
</item 9>

<item 10>
Richland County, South Carolina
As of the 2010 United States Census, there were 384,504 people, 145,194 households, and 89,357 families residing in the county. The population density was 507.9
inhabitants per square mile (196.1/km2). There were 161,725 housing units at an average density of 213.6 per square mile (82.5/km2). The racial makeup of the
county was 47.3% white, 45.9% black or African American, 2.2% Asian, 0.3% American Indian, 0.1% Pacific islander, 1.9% from other races, and 2.2% from two or
more races. Those of Hispanic or Latino origin made up 4.8% of the population.
</item 10>
=== END ITEM id=343dcaffa7d6044a ===

=== ITEM id=b079821251d535a3 ===
Gold sentences and facts:
Sentence 0: Fort Mitchell is a home rule-class city in Kenton County, Kentucky, in the United States. The population was 8,207 at the 2010 census.
  Fact 0.0: Fort Mitchell is a home rule-class city in Kenton County, Kentucky, in the United States.
  Fact 0.1: The population of Fort Mitchell was 8,207 at the 2010 census.
Sentence 1: Snappy Tomato Pizza is a pizza chain that started in Fort Mitchell, Kentucky, and has over 60 locations nationwide. Its headquarters are in Burlington, Kentucky. The chain specializes in pizza, but also serves calzones, hoagies, salads, pasta, dessert and appetizers.
  Fact 1.0: Snappy Tomato Pizza is a pizza chain that started in Fort Mitchell, Kentucky.
  Fact 1.1: Snappy Tomato Pizza has over 60 locations nationwide.
  Fact 1.2: Snappy Tomato Pizza's headquarters are in Burlington, Kentucky.
  Fact 1.3: The Snappy Tomato Pizza chain specializes in pizza.
  Fact 1.4: The Snappy Tomato Pizza chain also serves calzones, hoagies, salads, pasta, dessert and appetizers.

Retrieved items:
<item 1>
Kentucky Tavern
Kentucky Tavern is a brand of straight bourbon whiskey produced by the Sazerac Company at the Barton Distillery located in Bardstown, Kentucky, who acquired the
brand from United Distillers in 1995. The brand was originally produced and owned by the R. Monarch Distillery (RD #24, 2nd Dist.) of Owensboro, Kentucky, which
entered bankruptcy in 1898 and was purchased by James Thompson in 1901 who renamed the company Glenmore Distillery Company with locations in Owensboro and
Louisville, Kentucky. In 1903 The Kentucky Tavern trademark was first registered. Glenmore proved a successful and durable company, its main brand being
Kentucky Tavern. It is usually produced as an 80 proof liquor, although a 100 proof is also available.
</item 1>

<item 2>
New Haven, Connecticut
New Haven's greatest culinary claim to fame may be its pizza, which has been claimed to be among the best in the country, or even in the world. New Haven-style
pizza, called "apizza" (pronounced ah-BEETS, [aˈpitts] in the original Italian dialect), made its debut at the iconic Frank Pepe Pizzeria Napoletana (known as
Pepe's) in 1925. Apizza is baked in coal- or wood-fired brick ovens, and is notable for its thin crust. Apizza may be red (with a tomato-based sauce) or white
(with a sauce of garlic and olive oil), and pies ordered "plain" are made without the otherwise customary mozzarella cheese (originally smoked mozzarella, known
as "scamorza" in Italian). A white clam pie is a well-known specialty of the restaurants on Wooster Street in the Little Italy section of New Haven, including
Pepe's and Sally's Apizza (which opened in 1938). Modern Apizza on State Street, which opened in 1934, is also well-known.
</item 2>

<item 3>
Pizza Hut
Pizza Hut is an American restaurant chain and international franchise founded in 1958 by Dan and Frank Carney. The company is known for its Italian - American
cuisine menu including pizza and pasta, as well as side dishes and desserts. Pizza Hut has over 16,000 locations worldwide as of 2015, and is a subsidiary of
Yum! Brands, Inc., one of the world's largest restaurant companies.
</item 3>

<item 4>
Papa John's Pizza
The Papa John's restaurant was founded in 1984 when ``Papa ''John Schnatter knocked out a broom closet in the back of his father's tavern, Mick's Lounge, in
Jeffersonville, Indiana. He then sold his 1971 Camaro Z28 to purchase US $1,600 worth of used pizza equipment and began selling pizzas to the tavern's customers
out of the converted closet. His pizzas proved sufficiently popular that a year later he moved into an adjoining space. Dipping sauce specifically for pizza was
invented by Papa John's Pizza that same year, and has since become popular when eating pizza, especially the crust. The company went public in 1993. A year
later it had 500 stores, and by 1997 it had opened 1,500 stores. In 2009, Schnatter reacquired the Camaro back after offering a reward of $250,000 for the car.
</item 4>

<item 5>
Thompsonville, Kansas
Thompsonville is an unincorporated community in Jefferson County, Kansas, United States. It was established in 1851 by a group of Mormon settlers who refused to
follow the main group led by Brigham Young into the Salt Lake Valley of Utah. Among those settlers was Emily Trask Cutler, one of the plural wives of Heber C.
Kimball, counselor to Young and daughter of John Alpheus Cutler, who founded the Cutlerite sect at Manti, Iowa while en route with the main body to the Salt
Lake Valley.
</item 5>

<item 6>
Uncle Maddio's Pizza Joint
Uncle Maddio's Pizza Joint is a fast casual restaurant chain serving pizzas, salads and sandwiches with its headquarters in Atlanta, Georgia, United States.
</item 6>

<item 7>
Fort Mitchell, Kentucky
Fort Mitchell is a home rule-class city in Kenton County, Kentucky, in the United States. The population was 8,207 at the 2010 census.
</item 7>

<item 8>
Kirtley, Kentucky
Kirtley is an unincorporated community in Ohio County, Kentucky, United States. Kirtley is located near the Green River in western Ohio County, west-northwest
of Centertown.
</item 8>

<item 9>
Jet's Pizza
Jet's America, Inc. (doing business as Jet's Pizza) is an American pizza franchise restaurant. It was founded in 1978 in Sterling Heights, Michigan, and
operates primarily in the state of Michigan.
</item 9>

<item 10>
Snappy Tomato Pizza
Snappy Tomato Pizza is a pizza chain that started in Fort Mitchell, Kentucky, and has over 60 locations nationwide. Its headquarters are in Burlington,
Kentucky. The chain specializes in pizza, but also serves calzones, hoagies, salads, pasta, dessert and appetizers.
</item 10>
=== END ITEM id=b079821251d535a3 ===

=== ITEM id=4667c21f0bc83692 ===
Gold sentences and facts:
Sentence 0: Sno*Drift is a rally racing event held in Montmorency County, Michigan, annually, with headquarters in Atlanta, Michigan. The event is currently the first Rally America National Rally Championship event of the season. Currently the event is organized into three distinct rallies: the national championship event covering both days of rallying, and two regional rally events each covering one of the two days. Competitors may be entered in any or all of these events simultaneously.
  Fact 0.0: Sno*Drift is a rally racing event held in Montmorency County, Michigan, annually.
  Fact 0.1: Sno*Drift has headquarters in Atlanta, Michigan.
  Fact 0.2: Sno*Drift is currently the first Rally America National Rally Championship event of the season.
  Fact 0.3: Sno*Drift is currently organized into three distinct rallies.
  Fact 0.4: The three Sno*Drift rallies are the national championship event covering both days of rallying, and two regional rally events.
  Fact 0.5: Each of the two regional Sno*Drift rally events covers one of the two days.
  Fact 0.6: Competitors may be entered in any or all of the Sno*Drift events simultaneously.
Sentence 1: The largest municipality by population in Georgia is Atlanta with 420,003 residents, and the smallest municipality by population is Edge Hill with 24 residents. The largest municipality by land area is Augusta, a consolidated city - county, which spans 302.47 sq mi (783.4 km), while Edge Hill and Santa Claus are tied for the smallest at 0.18 sq mi (0.47 km) each.
  Fact 1.0: The largest municipality by population in Georgia is Atlanta, with 420,003 residents.
  Fact 1.1: The smallest municipality by population in Georgia is Edge Hill, with 24 residents.
  Fact 1.2: The largest municipality by land area in Georgia is Augusta, a consolidated city-county.
  Fact 1.3: Augusta spans 302.47 sq mi (783.4 km).
  Fact 1.4: Edge Hill and Santa Claus are tied for the smallest municipality by land area in Georgia.
  Fact 1.5: Edge Hill covers 0.18 sq mi (0.47 km).
  Fact 1.6: Santa Claus covers 0.18 sq mi (0.47 km).
Sentence 2: Alpena Power Company is a public utility company that provides electricity to most of Alpena County, Michigan, as well as southeastern Presque Isle County and the village of Hillman, in Montmorency County. The headquarters are located in Alpena, Michigan. The company was founded in 1881 by George N. Fletcher.
  Fact 2.0: Alpena Power Company is a public utility company.
  Fact 2.1: Alpena Power Company provides electricity to most of Alpena County, Michigan.
  Fact 2.2: Alpena Power Company provides electricity to southeastern Presque Isle County.
  Fact 2.3: Alpena Power Company provides electricity to the village of Hillman, in Montmorency County.
  Fact 2.4: The headquarters of Alpena Power Company are located in Alpena, Michigan.
  Fact 2.5: Alpena Power Company was founded in 1881.
  Fact 2.6: Alpena Power Company was founded by George N. Fletcher.
Sentence 3: As of November 2008, there is only one person on death row facing capital punishment who has not been convicted of murder. Demarcus Sears remains under a death sentence in Georgia for the crime of "kidnapping with bodily injury." Sears was convicted in 1986 for the kidnapping and bodily injury of victim Gloria Ann Wilbur. Wilbur was kidnapped and beaten in Georgia, raped in Tennessee, and murdered in Kentucky. Sears was never charged with the murder of Wilbur in Kentucky, but was sentenced to death by a jury in Georgia for "kidnapping with bodily injury."
  Fact 3.0: As of November 2008, there is only one person on death row facing capital punishment who has not been convicted of murder.
  Fact 3.1: Demarcus Sears remains under a death sentence in Georgia for the crime of 'kidnapping with bodily injury.'
  Fact 3.2: Demarcus Sears was convicted in 1986 for the kidnapping and bodily injury of victim Gloria Ann Wilbur.
  Fact 3.3: Gloria Ann Wilbur was kidnapped and beaten in Georgia.
  Fact 3.4: Gloria Ann Wilbur was raped in Tennessee.
  Fact 3.5: Gloria Ann Wilbur was murdered in Kentucky.
  Fact 3.6: Demarcus Sears was never charged with the murder of Gloria Ann Wilbur in Kentucky.
  Fact 3.7: Demarcus Sears was sentenced to death by a jury in Georgia for 'kidnapping with bodily injury.'

Retrieved items:
<item 1>
North Point Mall
North Point Mall is a shopping mall, located in Alpharetta, Georgia (an affluent suburb of Atlanta). The mall opened on October 20, 1993 as one of the largest
shopping malls in the country. The mall was the second final property built by Homart Development Company. As of 2018, North Point Mall is one of Atlanta's most
popular malls.
</item 1>

<item 2>
Capital punishment in the United States
As of November 2008, there is only one person on death row facing capital punishment who has not been convicted of murder. Demarcus Sears remains under a death
sentence in Georgia for the crime of "kidnapping with bodily injury." Sears was convicted in 1986 for the kidnapping and bodily injury of victim Gloria Ann
Wilbur. Wilbur was kidnapped and beaten in Georgia, raped in Tennessee, and murdered in Kentucky. Sears was never charged with the murder of Wilbur in Kentucky,
but was sentenced to death by a jury in Georgia for "kidnapping with bodily injury."
</item 2>

<item 3>
Georgia (U.S. state)
State of Georgia Flag Seal Nickname (s): Peach State, Empire State of the South Motto (s): Wisdom, Justice, Moderation State song (s): ``Georgia on My Mind
''Official language English Spoken languages English, Spanish (7.42%) Demonym Georgian Capital (and largest city) Atlanta Largest metro Atlanta metropolitan
area Area Ranked 24th Total 59,425 sq mi (153,909 km) Width 230 miles (370 km) Length 298 miles (480 km)% water 2.6 Latitude 30.356 -- 34.985 ° N Longitude
80.840 -- 85.605 ° W Population Ranked 8th Total 10,310,371 (2016 est.)
</item 3>

<item 4>
Capital punishment in the United States
In New Jersey and Illinois, all death row inmates had their sentences commuted to life in prison without parole when the death penalty repeal bills were signed
into law. In Maryland, Governor Martin O'Malley commuted the state's four remaining death sentences to life in prison without parole in January 2015. While the
bill repealing capital punishment in Connecticut was not retroactive, the Connecticut Supreme Court ruled in 2015 in State v. Santiago that the legislature's
decision to prospectively abolish capital punishment rendered it an offense to "evolving standards of decency," thus commuting the sentences of the 11 men
remaining on death row to life in prison without parole. New Mexico may yet execute two condemned inmates sentenced prior to abolition, and Nebraska has ten
death row inmates who may still be executed despite abolition.
</item 4>

<item 5>
Area code 404
Area code 404 of the North American Numbering Plan (NANP) identifies a numbering plan area (NPA) that covers Atlanta, Georgia and its closest suburbs, roughly
the area encircled by Interstate 285. It is an enclave area code, completely surrounded by area code 770, which serves most of Atlanta's suburbs. Both 404 and
770 are overlaid by area codes 678 and 470.
</item 5>

<item 6>
Georgia (U.S. state)
Density 165 / sq mi (65.4 / km) Ranked 18th Median household income $50,768 (39th) Elevation Highest point Brasstown Bald 4,784 ft (1,458 m) Mean 600 ft (180 m)
Lowest point Atlantic Ocean Sea level Before statehood Province of Georgia Admission to Union January 2, 1788 (4th) Governor Nathan Deal (R) Lieutenant Governor
Casey Cagle (R) Legislature Georgia General Assembly Upper house State Senate Lower house House of Representatives U.S. Senators Johnny Isakson (R) David Perdue
(R) U.S. House delegation 10 Republicans, 4 Democrats (list) Time zone Eastern: UTC − 5 / − 4 ISO 3166 US - GA Abbreviations GA, Ga. Website www.georgia.gov
</item 6>

<item 7>
List of municipalities in Georgia (U.S. state)
The largest municipality by population in Georgia is Atlanta with 420,003 residents, and the smallest municipality by population is Edge Hill with 24 residents.
The largest municipality by land area is Augusta, a consolidated city - county, which spans 302.47 sq mi (783.4 km), while Edge Hill and Santa Claus are tied
for the smallest at 0.18 sq mi (0.47 km) each.
</item 7>

<item 8>
Capital punishment in California
On July 16, 2014, federal judge Cormac J. Carney of the United States District Court ruled that California's death penalty system is unconstitutional because it
is arbitrary and plagued with delay. The state has not executed a prisoner since 2006. The judge stated that the current system violates the Eighth Amendment's
ban on cruel and unusual punishment by imposing a sentence that ``no rational jury or legislature could ever impose: life in prison, with the remote possibility
of death. ''
</item 8>

<item 9>
Atlanta in the American Civil War
In 1864, as feared by Jeremy F. Gilmer, Atlanta did indeed become the target of a major Union invasion. The area now covered by metropolitan Atlanta was the
scene of several fiercely contested battles, including the Battle of Peachtree Creek, the Battle of Atlanta, Battle of Ezra Church and the Battle of Jonesboro.
On September 1, 1864, Confederate Gen. John Bell Hood evacuated Atlanta, after a five - week siege mounted by Union Gen. William Sherman, and ordered all public
buildings and possible Confederate assets destroyed.
</item 9>

<item 10>
Capital punishment in the United States
The death penalty is sought and applied more often in some jurisdictions, not only between states but within states. A 2004 Cornell University study showed that
while 2.5 percent of murderers convicted nationwide were sentenced to the death penalty, in Nevada 6 percent were given the death penalty. Texas gave 2 percent
of murderers a death sentence, less than the national average. Texas, however, executed 40 percent of those sentenced, which was about four times higher than
the national average. California had executed only 1 percent of those sentenced.
</item 10>
=== END ITEM id=4667c21f0bc83692 ===
