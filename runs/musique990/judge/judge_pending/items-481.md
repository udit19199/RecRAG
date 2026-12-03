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

=== ITEM id=6ffaad31f5d0520f ===
Gold sentences and facts:
Sentence 0: The Cleveland Indians are an American professional baseball team based in Cleveland, Ohio. The Indians compete in Major League Baseball (MLB) as a member club of the American League (AL) Central division. Since , they have played at Progressive Field. The team's spring training facility is at Goodyear Ballpark in Goodyear, Arizona. Since their establishment as a major league franchise in 1901, the Indians have won two World Series championships: in 1920 and 1948, along with 10 Central Division titles and six American League pennants. The Indians' current World Series championship drought is the longest active drought among all 30 current Major League teams.
  Fact 0.0: The Cleveland Indians are an American professional baseball team based in Cleveland, Ohio.
  Fact 0.1: The Cleveland Indians compete in Major League Baseball (MLB).
  Fact 0.2: The Cleveland Indians are a member club of the American League (AL) Central division.
  Fact 0.3: The Cleveland Indians have played at Progressive Field since a date omitted from the sentence.
  Fact 0.4: The Cleveland Indians' spring training facility is at Goodyear Ballpark.
  Fact 0.5: Goodyear Ballpark is in Goodyear, Arizona.
  Fact 0.6: Since their establishment as a major league franchise in 1901, the Cleveland Indians have won two World Series championships.
  Fact 0.7: The Cleveland Indians won World Series championships in 1920 and 1948.
  Fact 0.8: Since their establishment as a major league franchise in 1901, the Cleveland Indians have won 10 Central Division titles.
  Fact 0.9: Since their establishment as a major league franchise in 1901, the Cleveland Indians have won six American League pennants.
  Fact 0.10: The Cleveland Indians' current World Series championship drought is the longest active drought among all 30 current Major League teams.
Sentence 1: Other legendary home run hitters include Jimmie Foxx, Mel Ott, Ted Williams, Mickey Mantle (who on September 10, 1960, mythically hit ``the longest home run ever ''at an estimated distance of 643 feet (196 m), although this was measured after the ball stopped rolling), Reggie Jackson, Harmon Killebrew, Ernie Banks, Mike Schmidt, Dave Kingman, Sammy Sosa (who hit 60 or more home runs in a season 3 times), Ken Griffey, Jr. and Eddie Mathews. In 1987, Joey Meyer of the Denver Zephyrs hit the longest verifiable home run in professional baseball history. The home run was measured at a distance of 582 feet (177 m) and was hit inside Denver's Mile High Stadium. Major League Baseball's longest verifiable home run distance is about 575 feet (175 m), by Babe Ruth, to straightaway center field at Tiger Stadium (then called Navin Field and before the double - deck), which landed nearly across the intersection of Trumbull and Cherry.
  Fact 1.0: Other legendary home run hitters include Jimmie Foxx, Mel Ott, Ted Williams, Mickey Mantle, Reggie Jackson, Harmon Killebrew, Ernie Banks, Mike Schmidt, Dave Kingman, Sammy Sosa, Ken Griffey, Jr., and Eddie Mathews.
  Fact 1.1: Mickey Mantle mythically hit 'the longest home run ever' on September 10, 1960.
  Fact 1.2: Mickey Mantle's mythical home run was at an estimated distance of 643 feet (196 m).
  Fact 1.3: The 643-foot distance for Mickey Mantle's home run was measured after the ball stopped rolling.
  Fact 1.4: Sammy Sosa hit 60 or more home runs in a season 3 times.
  Fact 1.5: In 1987, Joey Meyer of the Denver Zephyrs hit the longest verifiable home run in professional baseball history.
  Fact 1.6: Joey Meyer's home run was measured at a distance of 582 feet (177 m).
  Fact 1.7: Joey Meyer's home run was hit inside Denver's Mile High Stadium.
  Fact 1.8: Major League Baseball's longest verifiable home run distance is about 575 feet (175 m).
  Fact 1.9: Babe Ruth hit the home run measured at about 575 feet (175 m).
  Fact 1.10: Babe Ruth's 575-foot home run was hit to straightaway center field at Tiger Stadium.
  Fact 1.11: Tiger Stadium was then called Navin Field and was before the double-deck.
  Fact 1.12: Babe Ruth's 575-foot home run landed nearly across the intersection of Trumbull and Cherry.
Sentence 2: He was released by the Indians following the 1986 season. After a brief tour in the Minnesota Twins organization, Wilson signed as a free agent with the Seattle Mariners on March 1, 1988, playing five games for them in the 1989 season.
  Fact 2.0: Wilson was released by the Cleveland Indians following the 1986 season.
  Fact 2.1: After a brief tour in the Minnesota Twins organization, Wilson signed as a free agent with the Seattle Mariners.
  Fact 2.2: Wilson signed with the Seattle Mariners on March 1, 1988.
  Fact 2.3: Wilson played five games for the Seattle Mariners in the 1989 season.

Retrieved items:
<item 1>
Jim Delsing
His first professional contract was at the age of 16 in 1942 with Green Bay in the Wisconsin State League; he would spend five seasons in the minor leagues.
During his career, which spanned 822 games over 10 seasons, he played for the Chicago White Sox, New York Yankees, St. Louis Browns (whom he was playing for
when he pinch ran for Gaedel), Detroit Tigers, and Kansas City Athletics. His best year with the bat was in 1953, when he hit .288 with 11 home runs.
</item 1>

<item 2>
List of Major League Baseball all-time leaders in home runs by pitchers
Wes Ferrell holds the all - time Major League Baseball record for home runs hit while playing the position of pitcher. He hit 37 as a pitcher. Baseball Hall of
Famers Bob Lemon and Warren Spahn are tied for second with 35 career home runs apiece. Red Ruffing, Earl Wilson, and Don Drysdale are the only other pitchers to
hit at least 25 home runs. Jack Stivetts hit a total of 35 home runs in his playing career, 21 as a pitcher.
</item 2>

<item 3>
Jim Wilson (first baseman)
He was released by the Indians following the 1986 season. After a brief tour in the Minnesota Twins organization, Wilson signed as a free agent with the Seattle
Mariners on March 1, 1988, playing five games for them in the 1989 season.
</item 3>

<item 4>
Home run
Other legendary home run hitters include Jimmie Foxx, Mel Ott, Ted Williams, Mickey Mantle (who on September 10, 1960, mythically hit ``the longest home run
ever ''at an estimated distance of 643 feet (196 m), although this was measured after the ball stopped rolling), Reggie Jackson, Harmon Killebrew, Ernie Banks,
Mike Schmidt, Dave Kingman, Sammy Sosa (who hit 60 or more home runs in a season 3 times), Ken Griffey, Jr. and Eddie Mathews. In 1987, Joey Meyer of the Denver
Zephyrs hit the longest verifiable home run in professional baseball history. The home run was measured at a distance of 582 feet (177 m) and was hit inside
Denver's Mile High Stadium. Major League Baseball's longest verifiable home run distance is about 575 feet (175 m), by Babe Ruth, to straightaway center field
at Tiger Stadium (then called Navin Field and before the double - deck), which landed nearly across the intersection of Trumbull and Cherry.
</item 4>

<item 5>
Lee Smith (baseball)
A native of Jamestown in Bienville Parish in north Louisiana, Smith was scouted by Buck O'Neil and drafted by the Cubs in the 1975 MLB Draft. Smith was an
intimidating figure on the pitcher's mound at 6 feet, 6 inches (1.98 m) and 265 pounds (120 kg) with a 95-mile per hour (150 km/h) fastball. In , Smith set a
National League (NL) record with 47 saves for the St. Louis Cardinals, and was runner-up for the league's Cy Young Award; it was the second of three times he
led the NL in saves, and he later led the American League (AL) once while with the Baltimore Orioles in . He also set the major league career record for games
finished (802), and his 1,022 career games pitched were the third-most in history when he retired; he still holds the team records for career saves for the Cubs
(180), and he also held the Cardinals record (160) until 2006.
</item 5>

<item 6>
List of Major League Baseball career home run leaders
Barry Bonds holds the Major League Baseball home run record with 762. He passed Hank Aaron, who is currently second with 755, on August 7, 2007. The only other
player to have hit 700 or more is Babe Ruth with 714. Alex Rodriguez (696), Willie Mays (660), Ken Griffey, Jr. (630), Albert Pujols (626), Jim Thome (612), and
Sammy Sosa (609) are the only other players to have hit 600 or more.
</item 6>

<item 7>
Chicago Cubs
Hack Wilson set a record of 56 home-runs and 190 runs-batted-in in 1930, breaking Lou Gehrig's MLB record of 176 RBI. (In 1999, a long-lost extra RBI mistakenly
credited to Charlie Grimm had been found by Cooperstown researcher Cliff Kachline and verified by historian Jerome Holtzman, increasing the record number to
191.) As of 2014 the record still stands, with no serious threats coming since Gehrig (184) and Hank Greenberg (183) in the same era. The closest anyone has
come to the mark in the last 75 years was Manny Ramirez's 165 RBI in 1999. In addition to the RBI record, Wilson 56 home-runs stood as the National League
record until 1998, when Sammy Sosa and Mark McGwire hit 66 and 70, respectively. Wilson was named "Most Useful" player that year by the Baseball Writers'
Association of America, as the official N.L. Most Valuable Player Award was not awarded until the next season.
</item 7>

<item 8>
List of Major League Baseball career home run leaders
Barry Bonds holds the Major League Baseball home run record with 762. He passed Hank Aaron, who is currently second with 755, on August 7, 2007. The only other
player to have hit 700 or more is Babe Ruth with 714. Alex Rodriguez (696), Willie Mays (660), Ken Griffey, Jr. (630), Albert Pujols (613), Jim Thome (612), and
Sammy Sosa (609) are the only other players to have hit 600 or more.
</item 8>

<item 9>
List of Major League Baseball single-game home run leaders
Writers of Sporting News described hitting four home runs in a single Major League Baseball (MLB) game as ``baseball's greatest single - game accomplishment ''.
Eighteen players have accomplished the feat to date, the most recent being J.D. Martinez of the Arizona Diamondbacks on September 4, 2017 against the Los
Angeles Dodgers. No player has done this more than once in his career and no player has ever hit more than four in a game. Bobby Lowe was the first to hit four
home runs in a single game, doing so on May 30, 1894. Fans were reportedly so excited that they threw $160 in silver coins ($4,400 today) onto the field after
his fourth home run.
</item 9>

<item 10>
List of Major League Baseball single-game hits leaders
43 different players have recorded at least six hits in an extra-inning Major League Baseball (MLB) game to date. Only Jimmie Foxx has accomplished the feat
more than once in his career and no player has ever amassed more than nine hits in a game, with Johnny Burnett holding that distinction. Kirby Puckett is the
only player to collect six hits in both a nine - inning and an extra-inning game.
</item 10>
=== END ITEM id=6ffaad31f5d0520f ===

=== ITEM id=d54057d34ae68175 ===
Gold sentences and facts:
Sentence 0: Minneapolis lies on both banks of the Mississippi River, just north of the river's confluence with the Minnesota River, and adjoins Saint Paul, the state's capital. The city is abundantly rich in water, with 13 lakes, wetlands, the Mississippi River, creeks and waterfalls; many connected by parkways in the Chain of Lakes and the Grand Rounds National Scenic Byway. It was once the world's flour milling capital and a hub for timber. The city and surrounding region is the primary business center between Chicago and Seattle. As of 2018, Minneapolis was home to 6 Fortune 500 companies, and the Twin Cities were the fifth-largest hub of major corporate headquarters in the United States. As an integral link to the global economy, Minneapolis is categorized as a global city.
  Fact 0.0: Minneapolis lies on both banks of the Mississippi River.
  Fact 0.1: Minneapolis lies just north of the confluence of the Mississippi River with the Minnesota River.
  Fact 0.2: Minneapolis adjoins Saint Paul, the state's capital.
  Fact 0.3: Minneapolis is abundantly rich in water.
  Fact 0.4: Minneapolis has 13 lakes.
  Fact 0.5: Minneapolis has wetlands, the Mississippi River, creeks and waterfalls.
  Fact 0.6: Many of Minneapolis's bodies of water are connected by parkways in the Chain of Lakes and the Grand Rounds National Scenic Byway.
  Fact 0.7: Minneapolis was once the world's flour milling capital.
  Fact 0.8: Minneapolis was once a hub for timber.
  Fact 0.9: The city and surrounding region is the primary business center between Chicago and Seattle.
  Fact 0.10: As of 2018, Minneapolis was home to 6 Fortune 500 companies.
  Fact 0.11: As of 2018, the Twin Cities were the fifth-largest hub of major corporate headquarters in the United States.
  Fact 0.12: Minneapolis is an integral link to the global economy.
  Fact 0.13: Minneapolis is categorized as a global city.
Sentence 1: Koerner, Ray & Glover was a loose-knit group of three blues musicians from Minneapolis, Minnesota: "Spider" John Koerner on guitar and vocals, Dave "Snaker" Ray on guitar and vocals, and Tony "Little Sun" Glover on harmonica. They were notable figures of the revival of folk music and blues in the 1960s.
  Fact 1.0: Koerner, Ray & Glover was a loose-knit group of three blues musicians from Minneapolis, Minnesota.
  Fact 1.1: John 'Spider' Koerner played guitar and sang vocals in Koerner, Ray & Glover.
  Fact 1.2: Dave 'Snaker' Ray played guitar and sang vocals in Koerner, Ray & Glover.
  Fact 1.3: Tony 'Little Sun' Glover played harmonica in Koerner, Ray & Glover.
  Fact 1.4: Koerner, Ray & Glover were notable figures of the revival of folk music and blues in the 1960s.
Sentence 2: The Mississippi River is the chief river of the second - largest drainage system on the North American continent, second only to the Hudson Bay drainage system. Flowing entirely in the United States (although its drainage basin reaches into Canada), it rises in northern Minnesota and meanders slowly southwards for 2,320 miles (3,730 km) to the Mississippi River Delta at the Gulf of Mexico. With its many tributaries, the Mississippi's watershed drains all or parts of 31 U.S. states and 2 Canadian provinces between the Rocky and Appalachian Mountains. The Mississippi ranks as the fourth - longest and fifteenth - largest river in the world by discharge. The river either borders or passes through the states of Minnesota, Wisconsin, Iowa, Illinois, Missouri, Kentucky, Tennessee, Arkansas, Mississippi, and Louisiana.
  Fact 2.0: The Mississippi River is the chief river of the second-largest drainage system on the North American continent.
  Fact 2.1: The Mississippi River's drainage system is second only to the Hudson Bay drainage system.
  Fact 2.2: The Mississippi River flows entirely in the United States, although its drainage basin reaches into Canada.
  Fact 2.3: The Mississippi River rises in northern Minnesota.
  Fact 2.4: The Mississippi River meanders slowly southwards for 2,320 miles (3,730 km) to the Mississippi River Delta at the Gulf of Mexico.
  Fact 2.5: The Mississippi's watershed, with its many tributaries, drains all or parts of 31 U.S. states and 2 Canadian provinces.
  Fact 2.6: The Mississippi's watershed lies between the Rocky and Appalachian Mountains.
  Fact 2.7: The Mississippi River ranks as the fourth-longest river in the world.
  Fact 2.8: The Mississippi River ranks as the fifteenth-largest river in the world by discharge.
  Fact 2.9: The Mississippi River borders or passes through the states of Minnesota, Wisconsin, Iowa, Illinois, Missouri, Kentucky, Tennessee, Arkansas, Mississippi, and Louisiana.
Sentence 3: Lots More Blues, Rags and Hollers is an album by the blues trio Koerner, Ray & Glover, released in 1964.
  Fact 3.0: Lots More Blues, Rags and Hollers is an album by the blues trio Koerner, Ray & Glover.
  Fact 3.1: Lots More Blues, Rags and Hollers was released in 1964.

Retrieved items:
<item 1>
Lots More Blues, Rags and Hollers
Lots More Blues, Rags and Hollers is an album by the blues trio Koerner, Ray & Glover, released in 1964.
</item 1>

<item 2>
Gulf of Mexico
The Gulf of Mexico formed approximately 300 million years ago as a result of plate tectonics. The Gulf's basin is roughly oval and is approximately 810 nautical
miles (1,500 km; 930 mi) wide and floored by sedimentary rocks and recent sediments. It is connected to part of the Atlantic Ocean through the Florida Straits
between the U.S. and Cuba, and with the Caribbean (with which it forms the American Mediterranean Sea) via the Yucatán Channel between Mexico and Cuba. With the
narrow connection to the Atlantic, the Gulf experiences very small tidal ranges. The size of the Gulf basin is approximately 1.6 million km (615,000 sq mi).
Almost half of the basin is shallow continental shelf waters. The basin contains a volume of roughly 2,500 quadrillion liters (550 quadrillion Imperial gallons,
660 quadrillion US gallons, 2.5 million km or 600,000 cu mi).
</item 2>

<item 3>
Mississippi Joe Callicott
Callicott was born in Nesbit, Mississippi, United States. In 1929 he played second guitar in Garfield Akers' duet recording, "Cottonfield Blues". His "Love Me
Baby Blues" has been covered by various artists, e.g. (under the title of "France Chance") by Ry Cooder. Arhoolie Records recorded Callicott commercially in the
mid-1960s. Some of his 1967 recordings (recorded by the music historian, George Mitchell) were re-released in 2003, on the Fat Possum record label. His best
known recordings are "Great Long Ways From Home" and "Hoist Your Window and Let Your Curtain Down". Callicott also recorded, as noted by one music journalist,
"his lilting "Fare Thee Well Blues.""
</item 3>

<item 4>
Perdido River
Perdido River, historically Rio Perdido (1763), is a river in the U.S. states of Alabama and Florida; the Perdido, a designated Outstanding Florida Waters
river, forms part of the boundary between the two states along nearly its entire length and drains into the Gulf of Mexico. During the early 19th century it
played a central role in a series of rotating boundary changes and disputes among France, Spain, Great Britain, and the United States.
</item 4>

<item 5>
Mother-in-Law Lounge
The Mother-in-Law Lounge is a live music venue, pub and a shrine in New Orleans, Louisiana dedicated to the memory of rhythm and blues singer, Ernie K-Doe. It
is at the downtown river corner of Claiborne Avenue and Columbus Street in the 7th Ward of New Orleans. The exterior of the building is decorated with colorful
murals depicting K-Doe and other prominent figures in New Orleans music, especially people who collaborated with K-Doe.
</item 5>

<item 6>
Southern Yacht Club
The Southern Yacht Club is located in New Orleans, Louisiana's West End neighborhood, on the shores of Lake Pontchartrain. Established on July 21, 1849, it is
the second oldest yacht club in the United States and a founding member of the Gulf Yachting Association.
</item 6>

<item 7>
Gulf of Mexico
The Gulf of Mexico formed approximately 300 million years ago as a result of plate tectonics. The Gulf of Mexico basin is roughly oval and is approximately 810
nautical miles (1,500 km; 930 mi) wide and floored by sedimentary rocks and recent sediments. It is connected to part of the Atlantic Ocean through the Florida
Straits between the U.S. and Cuba, and with the Caribbean Sea (with which it forms the American Mediterranean Sea) via the Yucatán Channel between Mexico and
Cuba. With the narrow connection to the Atlantic, the Gulf experiences very small tidal ranges. The size of the Gulf basin is approximately 1.6 million km
(615,000 sq mi). Almost half of the basin is shallow continental shelf waters. The basin contains a volume of roughly 2,500 quadrillion liters (550 quadrillion
Imperial gallons, 660 quadrillion US gallons, 2.5 million km or 600,000 cu mi). The Gulf of Mexico is one of the most important offshore petroleum production
regions in the world, comprising one - sixth of the United States' total production.
</item 7>

<item 8>
Colorado River (Texas)
Its drainage basin and some of its usually dry tributaries extend into New Mexico. It flows generally southeast from Dawson County through Ballinger, Marble
Falls, Austin, Bastrop, Smithville, La Grange, Columbus, Wharton, and Bay City before emptying into the Gulf of Mexico at Matagorda Bay.
</item 8>

<item 9>
Blues
The bassist and prolific songwriter and composer Willie Dixon played a major role on the Chicago blues scene. He composed and wrote many standard blues songs of
the period, such as ``Hoochie Coochie Man '',`` I Just Want to Make Love to You'' (both penned for Muddy Waters) and, ``Wang Dang Doodle ''and`` Back Door Man''
for Howlin 'Wolf. Most artists of the Chicago blues style recorded for the Chicago - based Chess Records and Checker Records labels. Smaller blues labels of
this era included Vee - Jay Records and J.O.B. Records. During the early 1950s, the dominating Chicago labels were challenged by Sam Phillips' Sun Records
company in Memphis, which recorded B.B. King and Howlin 'Wolf before he moved to Chicago in 1960. After Phillips discovered Elvis Presley in 1954, the Sun label
turned to the rapidly expanding white audience and started recording mostly rock' n 'roll.
</item 9>

<item 10>
Gulf of Mexico
The Gulf of Mexico (Spanish: Golfo de México) is an ocean basin and a marginal sea of the Atlantic Ocean,  largely surrounded by the North American continent.
It is bounded on the northeast, north and northwest by the Gulf Coast of the United States, on the southwest and south by Mexico, and on the southeast by Cuba.
The U.S. states of Texas, Louisiana, Mississippi, Alabama, and Florida border the Gulf on the north, which are often referred to as the "Third Coast", in
comparison with the U.S. Atlantic and Pacific coasts.
</item 10>
=== END ITEM id=d54057d34ae68175 ===

=== ITEM id=15b87e71d8f58333 ===
Gold sentences and facts:
Sentence 0: Warren Hastings (6 December 1732 – 22 August 1818), an English statesman, was the first Governor of the Presidency of Fort William (Bengal), the head of the Supreme Council of Bengal, and thereby the first "de facto" Governor-General of India from 1774 to 1785. In 1787, he was accused of corruption and impeached, but after a long trial, he was acquitted in 1795. He was made a Privy Counsellor in 1814.
  Fact 0.0: Warren Hastings was born on 6 December 1732.
  Fact 0.1: Warren Hastings died on 22 August 1818.
  Fact 0.2: Warren Hastings was an English statesman.
  Fact 0.3: Warren Hastings was the first Governor of the Presidency of Fort William (Bengal).
  Fact 0.4: Warren Hastings was the head of the Supreme Council of Bengal.
  Fact 0.5: Warren Hastings was the first de facto Governor-General of India from 1774 to 1785.
  Fact 0.6: In 1787, Warren Hastings was accused of corruption and impeached.
  Fact 0.7: After a long trial, Warren Hastings was acquitted in 1795.
  Fact 0.8: Warren Hastings was made a Privy Counsellor in 1814.
Sentence 1: Viceroy and Governor - General of India Standard of the Governor - General Louis Mountbatten, the last Viceroy of India & the first governor - general during the dominion period Style His Excellency Residence Viceroy's House Appointer East India Company (to 1858) Monarch of India (from 1858) Formation 20 October 1774 First holder Warren Hastings Final holder Chakravarthi Rajagopalachari Abolished 26 January 1950
  Fact 1.0: The Viceroy and Governor-General of India has a standard.
  Fact 1.1: Louis Mountbatten was the last Viceroy of India.
  Fact 1.2: Louis Mountbatten was the first governor-general during the dominion period.
  Fact 1.3: The style of the Viceroy and Governor-General of India is His Excellency.
  Fact 1.4: The residence of the Viceroy and Governor-General of India is Viceroy's House.
  Fact 1.5: The East India Company was the appointer of the Viceroy and Governor-General of India until 1858.
  Fact 1.6: The Monarch of India was the appointer of the Viceroy and Governor-General of India from 1858.
  Fact 1.7: The office of Viceroy and Governor-General of India was formed on 20 October 1774.
  Fact 1.8: The first holder of the office was Warren Hastings.
  Fact 1.9: The final holder of the office was Chakravarthi Rajagopalachari.
  Fact 1.10: The office was abolished on 26 January 1950.

Retrieved items:
<item 1>
George V
George V (George Frederick Ernest Albert; 3 June 1865 -- 20 January 1936) was King of the United Kingdom and the British Dominions, and Emperor of India, from 6
May 1910 until his death in 1936.
</item 1>

<item 2>
British Empire
A deal between the two nations left the spice trade of the East Indies archipelago to the Netherlands and the textiles industry of India to England, but
textiles soon overtook spices in terms of profitability, and by 1720, in terms of sales, the British company had overtaken the Dutch.
</item 2>

<item 3>
Rashtrapati Niwas
The Rashtrapati Niwas, also known as Viceregal Lodge, is located on the Observatory Hills of Shimla, Himachal Pradesh, India. It was formerly the residence of
the British Viceroy of India. It houses some of the most ancient articles and photographs going back to the times of the British rule in India.
</item 3>

<item 4>
Punjab, Pakistan
Maharaja Ranjit Singh's death in the summer of 1839 brought political chaos and the subsequent battles of succession and the bloody infighting between the
factions at court weakened the state. Relationships with neighbouring British territories then broke down, starting the First Anglo-Sikh War; this led to a
British official being resident in Lahore and the annexation in 1849 of territory south of the Satluj to British India. After the Second Anglo-Sikh War in 1849,
the Sikh Empire became the last territory to be merged into British India. In Jhelum 35 British soldiers of HM XXIV regiment were killed by the local resistance
during the Indian Rebellion of 1857.[citation needed]
</item 4>

<item 5>
British Empire
Burma, which had been administered as part of the British Raj, and Sri Lanka gained their independence the following year in 1948. India, Pakistan and Sri Lanka
became members of the Commonwealth, while Burma chose not to join.
</item 5>

<item 6>
Queen Victoria
Victoria visited mainland Europe regularly for holidays. In 1889, during a stay in Biarritz, she became the first reigning monarch from Britain to set foot in
Spain when she crossed the border for a brief visit. By April 1900, the Boer War was so unpopular in mainland Europe that her annual trip to France seemed
inadvisable. Instead, the Queen went to Ireland for the first time since 1861, in part to acknowledge the contribution of Irish regiments to the South African
war. In July, her second son Alfred ("Affie") died; "Oh, God! My poor darling Affie gone too", she wrote in her journal. "It is a horrible year, nothing but
sadness & horrors of one kind & another."
</item 6>

<item 7>
Vernacular Press Act
In British India, the Vernacular Press Act (Act of 1878) was enacted to curtail the freedom of the Indian press and prevent the expression of criticism toward
British policies -- notably, the opposition that had grown with the outset of the Second Anglo - Afghan War (1878 -- 80). The act was proposed by Lord Lytton,
then Viceroy of India, and was unanimously passed by the Viceroy's Council on March 14, 1878. The act excluded English - language publications as it was meant
to control seditious writing in 'publications in Oriental languages' everywhere in the country, except for the South. But the British totally discriminated the
Indian Press.
</item 7>

<item 8>
Governor-General of India
Viceroy and Governor - General of India Standard of the Governor - General Louis Mountbatten, the last Viceroy of India & the first Governor - General during
the dominion period Style His Excellency Residence Viceroy's House Appointer East India Company (to 1858) Emperor of India (from 1858) Formation 20 October 1774
First holder Warren Hastings Final holder Chakravarthi Rajagopalachari Abolished 26 January 1950
</item 8>

<item 9>
Léon Émile Clément-Thomas
Léon Émile Clément-Thomas was Governor General for various colonies in the Second French Colonial Empire, notably that of Senegal from 1888 to 1890 and French
India from 1891 to 1896. In 1893 Clément-Thomas was made an honorary Knight Commander of the Indian Empire by the Government of British India.
</item 9>

<item 10>
British Empire
The pro-decolonisation Labour government, elected at the 1945 general election and led by Clement Attlee, moved quickly to tackle the most pressing issue facing
the empire: that of Indian independence. India's two major political parties—the Indian National Congress and the Muslim League—had been campaigning for
independence for decades, but disagreed as to how it should be implemented. Congress favoured a unified secular Indian state, whereas the League, fearing
domination by the Hindu majority, desired a separate Islamic state for Muslim-majority regions. Increasing civil unrest and the mutiny of the Royal Indian Navy
during 1946 led Attlee to promise independence no later than 1948. When the urgency of the situation and risk of civil war became apparent, the newly appointed
(and last) Viceroy, Lord Mountbatten, hastily brought forward the date to 15 August 1947. The borders drawn by the British to broadly partition India into Hindu
and Muslim areas left tens of millions as minorities in the newly independent states of India and Pakistan. Millions of Muslims subsequently crossed from India
to Pakistan and Hindus vice versa, and violence between the two communities cost hundreds of thousands of lives.
</item 10>

<item 11>
Subsidiary alliance
It was framed by Lord Wellesley, British Governor - General in India from 1798 to 1805. Early in his governorship, Wellesley adopted a policy of
non-intervention in the princely states, but he later adopted the policy of forming subsidiary alliances, which played a major role in the expansion of British
rule in India.
</item 11>

<item 12>
Saint Helena
In 1657, Oliver Cromwell granted the English East India Company a charter to govern Saint Helena and the following year the company decided to fortify the
island and colonise it with planters. The first governor, Captain John Dutton, arrived in 1659, making Saint Helena one of Britain's oldest colonies outside
North America and the Caribbean. A fort and houses were built. After the Restoration of the English monarchy in 1660, the East India Company received a royal
charter giving it the sole right to fortify and colonise the island. The fort was renamed James Fort and the town Jamestown, in honour of the Duke of York,
later James II of England.
</item 12>

<item 13>
Monarchy of the United Kingdom
In 1714, Queen Anne was succeeded by her second cousin, and Sophia's son, George I, Elector of Hanover, who consolidated his position by defeating Jacobite
rebellions in 1715 and 1719. The new monarch was less active in government than many of his British predecessors, but retained control over his German kingdoms,
with which Britain was now in personal union. Power shifted towards George's ministers, especially to Sir Robert Walpole, who is often considered the first
British prime minister, although the title was not then in use. The next monarch, George II, witnessed the final end of the Jacobite threat in 1746, when the
Catholic Stuarts were completely defeated. During the long reign of his grandson, George III, Britain's American colonies were lost, the former colonies having
formed the United States of America, but British influence elsewhere in the world continued to grow, and the United Kingdom of Great Britain and Ireland was
created by the Acts of Union 1800.
</item 13>

<item 14>
Vallabhbhai Patel
Vallabhbhai  Patel (31 October 1875 – 15 December 1950), popularly known as Sardar Patel, was an Indian politician. He served as the first Deputy Prime Minister
of India. He was an Indian barrister and statesman, a senior leader of the Indian National Congress and a founding father of the Republic of India who played a
leading role in the country's struggle for independence and guided its integration into a united, independent nation. In India and elsewhere, he was often
called Sardar, meaning "chief" in Hindi, Urdu, and Persian. He acted as Home Minister during the political integration of India and the Indo-Pakistani War of
1947.Patel was raised in the countryside of state of Gujarat. He was a successful lawyer. He subsequently organised peasants from Kheda, Borsad, and Bardoli in
Gujarat in non-violent civil disobedience against the British Raj, becoming one of the most influential leaders in Gujarat. He was appointed as the 49th
President of Indian National Congress, organising the party for elections in 1934 and 1937 while promoting the Quit India Movement.
</item 14>

<item 15>
Victoria (Australia)
After the founding of the colony of New South Wales in 1788, Australia was divided into an eastern half named New South Wales and a western half named New
Holland, under the administration of the colonial government in Sydney. The first European settlement in the area later known as Victoria was established in
October 1803 under Lieutenant-Governor David Collins at Sullivan Bay on Port Phillip. It consisted of 402 people (5 Government officials, 9 officers of marines,
2 drummers, and 39 privates, 5 soldiers' wives, and a child, 307 convicts, 17 convicts' wives, and 7 children). They had been sent from England in HMS Calcutta
under the command of Captain Daniel Woodriff, principally out of fear that the French, who had been exploring the area, might establish their own settlement and
thereby challenge British rights to the continent.
</item 15>

<item 16>
New Delhi
The foundation stone of the city was laid by George V, Emperor of India during the Delhi Durbar of 1911. It was designed by British architects, Sir Edwin
Lutyens and Sir Herbert Baker. The new capital was inaugurated on 13 February 1931, by Viceroy and Governor - General of India Lord Irwin.
</item 16>

<item 17>
Henry Havelock
Major General Sir Henry Havelock KCB (5 April 1795 – 24 November 1857) was a British general who is particularly associated with India and his recapture of
Cawnpore during the Indian Rebellion of 1857 (First War of Independence, Sepoy Mutiny).
</item 17>

<item 18>
History of India
After this victory, Nader captured and sacked Delhi, carrying away many treasures, including the Peacock Throne. The Mughal dynasty was reduced to puppet rulers
by 1757. The remnants of the Mughal dynasty were finally defeated during the Indian Rebellion of 1857, also called the 1857 War of Independence, and the remains
of the empire were formally taken over by the British while the Government of India Act 1858 let the British Crown assume direct control of India in the form of
the new British Raj.
</item 18>

<item 19>
Victorian era
Victorian era 1837 -- 1901 Queen Victoria by Bassano (1887) Preceded by Regency era Followed by Edwardian era Monarch Victoria Leader (s) Lord Melbourne Sir
Robert Peel Lord John Russell Lord Derby Lord Aberdeen Lord Palmerston Benjamin Disraeli William Ewart Gladstone Lord Salisbury Lord Rosebery
</item 19>

<item 20>
Secretary of State for India
The Secretary of State for India or India Secretary was the British Cabinet minister and the political head of the India Office responsible for the governance
of the British Raj (India), Aden, and Burma. The post was created in 1858 when the East India Company's rule in Bengal ended and India except for the Princely
States was brought under the direct administration of the government in London, beginning the official colonial period under the British Empire.
</item 20>

<item 21>
Queen Victoria
Her reign of 63 years and seven months was longer than that of any of her predecessors and is known as the Victorian era. It was a period of industrial,
cultural, political, scientific, and military change within the United Kingdom, and was marked by a great expansion of the British Empire. She was the last
British monarch of the House of Hanover. Her son and successor, Edward VII, initiated the House of Saxe-Coburg and Gotha, the line of his father.
</item 21>

<item 22>
Victoria & Abdul
Judi Dench as Queen Victoria Ali Fazal as Abdul Karim Eddie Izzard as Bertie, Prince of Wales Tim Pigott - Smith as Sir Henry Ponsonby Adeel Akhtar as Mohammed
Simon Callow as Mr. Puccini Michael Gambon as Lord Salisbury Julian Wadham as Alick Yorke Olivia Williams as Jane Spencer, Baroness Churchill Fenella Woolgar as
Miss Phipps Jonathan Harden as The Kaiser Paul Higgins as Sir James Reid, Physician to the Queen Robin Soans as Arthur Bigge Sukh Ojla as Mrs. Karim
</item 22>

<item 23>
Governor-General of India
Viceroy and Governor - General of India Standard of the Governor - General Louis Mountbatten, the last Viceroy of India & the first governor - general during
the dominion period Style His Excellency Residence Viceroy's House Appointer East India Company (to 1858) Monarch of India (from 1858) Formation 20 October 1774
First holder Warren Hastings Final holder Chakravarthi Rajagopalachari Abolished 26 January 1950
</item 23>

<item 24>
Modern history
The development of New Imperialism saw the conquest of nearly all eastern hemisphere territories by colonial powers. The commercial colonization of India
commenced in 1757, after the Battle of Plassey, when the Nawab of Bengal surrendered his dominions to the British East India Company, in 1765, when the Company
was granted the diwani, or the right to collect revenue, in Bengal and Bihar, or in 1772, when the Company established a capital in Calcutta, appointed its
first Governor-General, Warren Hastings, and became directly involved in governance.
</item 24>

<item 25>
Postage stamps and postal history of India
Although the Indian Post Office was established in 1837, Asia's first adhesive stamp, the Scinde Dawk, was introduced in 1852 by Sir Bartle Frere, the British
East India Company's administrator of the province of Sind. The Indian postal system developed into an extensive, dependable and robust network providing
connectivity to almost all parts of India, Burma, the Straits Settlements and other areas controlled by the British East India Company (EIC). Based on the model
postal system introduced in England by the reformer, Rowland Hill, efficient postal services were provided at a low cost and enabled the smooth commercial,
military and administrative functioning of the EIC and its successor, the British Raj. The Imperial Posts co-existed with the several postal systems maintained
by various Indian states, some of which produced stamps for use within their respective dominions, while British Indian postage stamps were required for sending
mail beyond the boundaries of these states. Telegraphy and telephony made their appearance as part of the Posts before becoming separate departments. After the
Independence of India in 1947, the Indian postal service continues to function on a countrywide basis and provides many valuable, low cost services to the
public of India.
</item 25>

<item 26>
New Delhi
Calcutta (now Kolkata) was the capital of India during the British Raj until December 1911. Calcutta had become the epicenter of the nationalist movements since
the late nineteenth century led to the Partition of Bengal by then Viceroy of British India Lord Curzon. This created massive political and religious upsurge
including political assassinations of British officials in Calcutta. The anti-colonial sentiments amongst public leading to complete boycott of British goods
forced the colonial government to reunite the Bengal partition and immediate shift of the capital to New Delhi.
</item 26>

<item 27>
New Delhi
The foundation stone of the city was laid by George V, Emperor of India during the Delhi Durbar of 1911. It was designed by British architects, Sir Edwin
Lutyens and Sir Herbert Baker. The new capital was inaugurated on 13 February 1931, by India's Viceroy Lord Irwin.
</item 27>

<item 28>
British Raj
The British Raj (/ rɑːdʒ /; from rāj, literally, ``rule ''in Hindustani) was the rule by the British Crown in the Indian subcontinent between 1858 and 1947. The
rule is also called Crown rule in India, or direct rule in India. The region under British control was commonly called British India or simply India in
contemporaneous usage, and included areas directly administered by the United Kingdom, which were collectively called British India, and those ruled by
indigenous rulers, but under British tutelage or paramountcy, and called the princely states. The de facto political amalgamation was also called the Indian
Empire and after 1876 issued passports under that name. As India, it was a founding member of the League of Nations, a participating nation in the Summer
Olympics in 1900, 1920, 1928, 1932, and 1936, and a founding member of the United Nations in San Francisco in 1945.
</item 28>

<item 29>
Warren Hastings
Warren Hastings (6 December 1732 – 22 August 1818), an English statesman, was the first Governor of the Presidency of Fort William (Bengal), the head of the
Supreme Council of Bengal, and thereby the first "de facto" Governor-General of India from 1774 to 1785. In 1787, he was accused of corruption and impeached,
but after a long trial, he was acquitted in 1795. He was made a Privy Counsellor in 1814.
</item 29>

<item 30>
West Pakistan
The office of Governor of West Pakistan was a largely ceremonial position but later Governors wielded some executive powers as well. The first Governor was
Mushtaq Ahmed Gurmani, who was also the last Governor of West Punjab. Ayub Khan abolished the Governor's office and instead established the Martial Law
Administrator of West Pakistan (MLA West).
</item 30>

<item 31>
British Raj
This system of governance was instituted on 28 June 1858, when, after the Indian Rebellion of 1857, the rule of the British East India Company was transferred
to the Crown in the person of Queen Victoria (who, in 1876, was proclaimed Empress of India). It lasted until 1947, when Britain ′ s Indian Empire was
partitioned into two sovereign dominion states: the Dominion of India (later the Republic of India) and the Dominion of Pakistan (later the Islamic Republic of
Pakistan, the eastern part of which, still later, became the People's Republic of Bangladesh). At the inception of the Raj in 1858, Lower Burma was already a
part of British India; Upper Burma was added in 1886, and the resulting union, Burma, was administered as an autonomous province until 1937, when it became a
separate British colony, gaining its own independence in 1948.
</item 31>

<item 32>
Gandhi–Irwin Pact
The Gandhi Irwin Pact was a political agreement signed by Mahatma Gandhi and the then Viceroy of India, Lord Irwin on 5 March 1931 before the second Round Table
Conference in London. Before this, the viceroy Lord Irwin announced in October 1929, a vague offer of 'dominion status' for India in an unspecified future and a
Round Table Conference to discuss a future constitution. The second round table conference which was held in 1931.
</item 32>

<item 33>
Queen Victoria
After the Indian Rebellion of 1857, the British East India Company, which had ruled much of India, was dissolved, and Britain's possessions and protectorates on
the Indian subcontinent were formally incorporated into the British Empire. The Queen had a relatively balanced view of the conflict, and condemned atrocities
on both sides. She wrote of "her feelings of horror and regret at the result of this bloody civil war", and insisted, urged on by Albert, that an official
proclamation announcing the transfer of power from the company to the state "should breathe feelings of generosity, benevolence and religious toleration". At
her behest, a reference threatening the "undermining of native religions and customs" was replaced by a passage guaranteeing religious freedom.
</item 33>

<item 34>
Hicky's Bengal Gazette
Hicky's Bengal Gazette or the Original Calcutta General Advertiser was an English language weekly newspaper published in Kolkata (then Calcutta), the capital of
British India. It was the first newspaper printed in Asia, and was published for two years, before the East India Company seized the newspaper's types and
printing press. Founded by James Augustus Hicky, a highly eccentric Irishman who had previously spent two years in jail for debt, the newspaper was a strong
critic of the administration of the Governor General Warren Hastings. The newspaper was important for its provocative journalism well before its time and its
fight for free expression in India.
</item 34>

<item 35>
Nawabs of Bengal and Murshidabad
After the defeat at Battle of Buxar and grant of the Diwani (revenue collection) of Bengal by the then Mughal Emperor Shah Alam II, to the British East India
Company in August 1765 and the appointment of Warren Hastings by the East India Company as their first Governor General of Bengal in 1773, the Nawabs authority
became restricted. By 1773, British East India company asserted much authority and formed the Bengal Presidency over areas ruled by the Nawabs i.e. the Bengal
subah, along with some other regions and abolished the system of Dual Government. In 1793 (during Nawab Mubarak ud - Daulah's reign), the Nizamat (military
power, civil and criminal justice) was abolished, British East India company thus annexed this former Mughal province as part of their empire and took complete
control of the region, and the Nawabs of Bengal became mere pensioners of the British East India Company. All the Diwan offices except the Diwan Ton were also
abolished.
</item 35>

<item 36>
Queen Victoria
Victoria was pleased when Gladstone resigned in 1885 after his budget was defeated. She thought his government was "the worst I have ever had", and blamed him
for the death of General Gordon at Khartoum. Gladstone was replaced by Lord Salisbury. Salisbury's government only lasted a few months, however, and Victoria
was forced to recall Gladstone, whom she referred to as a "half crazy & really in many ways ridiculous old man". Gladstone attempted to pass a bill granting
Ireland home rule, but to Victoria's glee it was defeated. In the ensuing election, Gladstone's party lost to Salisbury's and the government switched hands
again.
</item 36>

<item 37>
Governor-General of the Philippines
Governor - General of the Philippines Residence Fort San Pedro (1565 -- 1572) Palacio del Gobernador (1572 -- 1863) Malacañang Palace (1863 -- 1945) Mansion
House (1942 -- 1945) Appointer Viceroy of New Spain Monarch of Spain Monarch of Great Britain President of the United States Emperor of Japan Precursor Various,
the barangay system Formation 27 April 1565 First holder Miguel López de Legazpi (under Spain) Dawsonne Drake (under Great Britain) Wesley Merritt (under the
United States) Masaharu Homma (under Japan) Final holder Diego de los Ríos (under Spain) Dawsonne Drake (under Great Britain) Frank Murphy (under the United
States) Tomoyuki Yamashita (under Japan) Abolished 6 October 1945 Succession President of the Philippines
</item 37>

<item 38>
Queen Victoria
Through Victoria's reign, the gradual establishment of a modern constitutional monarchy in Britain continued. Reforms of the voting system increased the power
of the House of Commons at the expense of the House of Lords and the monarch. In 1867, Walter Bagehot wrote that the monarch only retained "the right to be
consulted, the right to encourage, and the right to warn". As Victoria's monarchy became more symbolic than political, it placed a strong emphasis on morality
and family values, in contrast to the sexual, financial and personal scandals that had been associated with previous members of the House of Hanover and which
had discredited the monarchy. The concept of the "family monarchy", with which the burgeoning middle classes could identify, was solidified.
</item 38>

<item 39>
Queen Victoria
In 1839, Melbourne resigned after Radicals and Tories (both of whom Victoria detested) voted against a bill to suspend the constitution of Jamaica. The bill
removed political power from plantation owners who were resisting measures associated with the abolition of slavery. The Queen commissioned a Tory, Sir Robert
Peel, to form a new ministry. At the time, it was customary for the prime minister to appoint members of the Royal Household, who were usually his political
allies and their spouses. Many of the Queen's ladies of the bedchamber were wives of Whigs, and Peel expected to replace them with wives of Tories. In what
became known as the bedchamber crisis, Victoria, advised by Melbourne, objected to their removal. Peel refused to govern under the restrictions imposed by the
Queen, and consequently resigned his commission, allowing Melbourne to return to office.
</item 39>

<item 40>
British Empire
At the end of the 16th century, England and the Netherlands began to challenge Portugal's monopoly of trade with Asia, forming private joint-stock companies to
finance the voyages—the English, later British, East India Company and the Dutch East India Company, chartered in 1600 and 1602 respectively. The primary aim of
these companies was to tap into the lucrative spice trade, an effort focused mainly on two regions; the East Indies archipelago, and an important hub in the
trade network, India. There, they competed for trade supremacy with Portugal and with each other. Although England ultimately eclipsed the Netherlands as a
colonial power, in the short term the Netherlands' more advanced financial system and the three Anglo-Dutch Wars of the 17th century left it with a stronger
position in Asia. Hostilities ceased after the Glorious Revolution of 1688 when the Dutch William of Orange ascended the English throne, bringing peace between
the Netherlands and England.
</item 40>

<item 41>
East India Company
By 1803, at the height of its rule in India, the British East India company had a private army of about 260,000 -- twice the size of the British Army, with
Indian revenues of £13,464,561, and expenses of £14,017,473. The company eventually came to rule large areas of India with its private armies, exercising
military power and assuming administrative functions. Company rule in India effectively began in 1757 and lasted until 1858, when, following the Indian
Rebellion of 1857, the Government of India Act 1858 led to the British Crown's assuming direct control of the Indian subcontinent in the form of the new British
Raj.
</item 41>

<item 42>
East India Company
During its first century of operation, the focus of the company was trade, not the building of an empire in India. Company interests turned from trade to
territory during the 18th century as the Mughal Empire declined in power and the East India Company struggled with its French counterpart, the French East India
Company (Compagnie française des Indes orientales) during the Carnatic Wars of the 1740s and 1750s. The battles of Plassey and Buxar, in which the British
defeated the Bengali powers, left the company in control of Bengal and a major military and political power in India. In the following decades it gradually
increased the extent of the territories under its control, controlling the majority of the Indian subcontinent either directly or indirectly via local puppet
rulers under the threat of force by its Presidency armies, much of which were composed of native Indian sepoys.
</item 42>

<item 43>
Prime minister
In the UK, where devolved government is in place, the leaders of the Scottish, Northern Irish and Welsh Governments are styled First Minister. In India, The
Prime Minister is referred to as "Pradhan Mantri", meaning "prime minister". In Pakistan, the prime minister is referred to as "Wazir-e-Azam", meaning "Grand
Vizier".
</item 43>

<item 44>
Thomas Roe
In 1614, Roe was elected Member of Parliament for Tamworth. From 1615 to 1618, he was ambassador to the court at Agra, India, of the Great Mughal Ruler,
Jahangir. The principal object of the mission was to obtain protection for the East India Company `s factory at Surat. At the Mughal court, Roe allegedly became
a favorite of Jahangir and may have been his drinking partner. This greatly enhanced Roe's status with the Mughals. His journal was a valuable source of
information for the reign of Jahangir.
</item 44>

<item 45>
British Empire
The foundations of the British Empire were laid when England and Scotland were separate kingdoms. In 1496 King Henry VII of England, following the successes of
Spain and Portugal in overseas exploration, commissioned John Cabot to lead a voyage to discover a route to Asia via the North Atlantic. Cabot sailed in 1497,
five years after the European discovery of America, and although he successfully made landfall on the coast of Newfoundland (mistakenly believing, like
Christopher Columbus, that he had reached Asia), there was no attempt to found a colony. Cabot led another voyage to the Americas the following year but nothing
was heard of his ships again.
</item 45>

<item 46>
Rashtrapati Bhavan
When Chakravarti Rajagopalachari assumed the office as the first Indian - born Governor General of India and became the occupant of this building he preferred
to stay in a few rooms which is now the family wing of the President and converted the then Viceroy's apartments into the Guest Wing where visiting heads of
state stay while in India.
</item 46>

<item 47>
Queen Victoria
Victoria (Alexandrina Victoria; 24 May 1819 -- 22 January 1901) was Queen of the United Kingdom of Great Britain and Ireland from 20 June 1837 until her death.
On 1 May 1876, she adopted the additional title of Empress of India.
</item 47>

<item 48>
List of governors-general of India
After the Indian Rebellion of 1857, the company rule was brought to an end, and the British India along with princely states came under the direct rule of the
Crown. The Government of India Act 1858 created the office of Secretary of State for India in 1858 to oversee the affairs of India, which was advised by a new
Council of India with 15 members (based in London). The existing Council of Four was formally renamed as the Council of Governor General of India or Executive
Council of India. The Council of India was later abolished by Government of India Act 1935.
</item 48>

<item 49>
Governor-General of India
Upon independence in August 1947, the title of Viceroy was abolished. The representative of the British Sovereign became known once again as the Governor -
General. C. Rajagopalachari became the only Indian Governor - General. However, once India acquired independence, the Governor - General's role became almost
entirely ceremonial, with power being exercised on a day - to - day basis by the Indian cabinet. After the nation became a republic in 1950, the President of
India continued to perform the same functions.
</item 49>

<item 50>
Imperialism
Britain's imperialist ambitions can be seen as early as the sixteenth century. In 1599 the British East India Company was established and was chartered by Queen
Elizabeth in the following year. With the establishment of trading posts in India, the British were able to maintain strength relative to others empires such as
the Portuguese who already had set up trading posts in India. In 1767 political activity caused exploitation of the East India Company causing the plundering of
the local economy, almost bringing the company into bankruptcy.
</item 50>
=== END ITEM id=15b87e71d8f58333 ===
