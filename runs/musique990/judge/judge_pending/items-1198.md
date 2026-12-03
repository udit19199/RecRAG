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

=== ITEM id=1907b628bbd90703 ===
Gold sentences and facts:
Sentence 0: Cynthia Lillian Lennon ("née" Powell; 10 September 1939 – 1 April 2015) was the first wife of English musician John Lennon and mother of Julian Lennon. She grew up in the middle-class section of Hoylake, on the Wirral Peninsula in North West England. At the age of 12, she was accepted into the Junior Art School and was later enrolled in the Liverpool College of Art. John Lennon also attended the college; a meeting with Powell in a calligraphy class led to their relationship.
  Fact 0.0: Cynthia Lillian Lennon (née Powell) was born on 10 September 1939.
  Fact 0.1: Cynthia Lillian Lennon died on 1 April 2015.
  Fact 0.2: Cynthia Lillian Lennon was the first wife of English musician John Lennon.
  Fact 0.3: Cynthia Lillian Lennon was the mother of Julian Lennon.
  Fact 0.4: Cynthia Lillian Lennon grew up in the middle-class section of Hoylake.
  Fact 0.5: Hoylake is on the Wirral Peninsula in North West England.
  Fact 0.6: Cynthia Lillian Lennon was accepted into the Junior Art School at the age of 12.
  Fact 0.7: Cynthia Lillian Lennon was later enrolled in the Liverpool College of Art.
  Fact 0.8: John Lennon also attended the Liverpool College of Art.
  Fact 0.9: A meeting between Cynthia Lillian Lennon and John Lennon in a calligraphy class led to their relationship.
Sentence 1: ``Hey Jude ''is a song by the English rock band the Beatles, written by Paul McCartney and credited to Lennon -- McCartney. The ballad evolved from`` Hey Jules'', a song McCartney wrote to comfort John Lennon's son, Julian, during his parents' divorce. ``Hey Jude ''begins with a verse - bridge structure incorporating McCartney's vocal performance and piano accompaniment; further instrumentation is added as the song progresses. After the fourth verse, the song shifts to a fade - out coda that lasts for more than four minutes.
  Fact 1.0: "Hey Jude" is a song by the English rock band the Beatles.
  Fact 1.1: "Hey Jude" was written by Paul McCartney.
  Fact 1.2: "Hey Jude" is credited to Lennon–McCartney.
  Fact 1.3: The ballad "Hey Jude" evolved from "Hey Jules".
  Fact 1.4: "Hey Jules" was a song McCartney wrote to comfort John Lennon's son, Julian, during his parents' divorce.
  Fact 1.5: "Hey Jude" begins with a verse-bridge structure.
  Fact 1.6: The verse-bridge structure of "Hey Jude" incorporates McCartney's vocal performance and piano accompaniment.
  Fact 1.7: Further instrumentation is added to "Hey Jude" as the song progresses.
  Fact 1.8: After the fourth verse, "Hey Jude" shifts to a fade-out coda.
  Fact 1.9: The fade-out coda of "Hey Jude" lasts for more than four minutes.

Retrieved items:
<item 1>
Mama's Little Girl
"Mama's Little Girl" is a song by Paul McCartney that was taped in March 1972 during the "Red Rose Speedway" recording sessions.
</item 1>

<item 2>
Freedom (Paul McCartney song)
"Freedom" is a song written and recorded by Paul McCartney in response to the September 11 attacks in 2001. McCartney was in New York City at the time of the
attacks and witnessed the event while sitting in a plane parked on the tarmac at New York's John F. Kennedy Airport.
</item 2>

<item 3>
Hey Jude
``Hey Jude ''is a song by the English rock band the Beatles, written by Paul McCartney and credited to Lennon -- McCartney. The ballad evolved from`` Hey
Jules'', a song McCartney wrote to comfort John Lennon's son, Julian, during his parents' divorce. ``Hey Jude ''begins with a verse - bridge structure
incorporating McCartney's vocal performance and piano accompaniment; further instrumentation is added as the song progresses. After the fourth verse, the song
shifts to a fade - out coda that lasts for more than four minutes.
</item 3>

<item 4>
Cynthia Lennon
Cynthia Lillian Lennon ("née" Powell; 10 September 1939 – 1 April 2015) was the first wife of English musician John Lennon and mother of Julian Lennon. She grew
up in the middle-class section of Hoylake, on the Wirral Peninsula in North West England. At the age of 12, she was accepted into the Junior Art School and was
later enrolled in the Liverpool College of Art. John Lennon also attended the college; a meeting with Powell in a calligraphy class led to their relationship.
</item 4>

<item 5>
Lennon–McCartney
Lennon -- McCartney (sometimes McCartney -- Lennon) was the songwriting partnership between English musicians John Lennon (9 October 1940 -- 8 December 1980)
and Paul McCartney (born 18 June 1942) of the Beatles. It is one of the best known and most successful musical collaborations in history, with the Beatles
selling over 600 million records, tapes and CDs as of 2004. Between 1962 and 1969, the partnership published approximately 180 jointly credited songs, of which
the vast majority were recorded by the Beatles, forming the bulk of their catalogue.
</item 5>

<item 6>
She's a Woman
``She's a Woman ''has been described as an example of the rock and roll and rhythm and blues genres. The song, penned mainly by Paul McCartney (Lennon helped
with the lyric and bridge) was his attempt at imitating the vocal style of Little Richard. This is why the song is in such a high register, even for McCartney's
tenor range. Some takes of the song (especially recordings of live concerts) feature an extended outro.
</item 6>

<item 7>
Michelle (song)
``Michelle ''is a love ballad by the Beatles, composed principally by Paul McCartney, with the middle eight co-written with John Lennon. It is featured on their
Rubber Soul album, released in December 1965. The song is unusual among Beatles recordings in that some of its lead vocals are in French, although`` Paperback
Writer'' contains the backing vocals ``Frère Jacques ''.`` Michelle'' won the Grammy Award for Song of the Year in 1967 and has since become one of the best
known and most often recorded of all Beatles songs.
</item 7>

<item 8>
Lennon–McCartney
Lennon -- McCartney was the songwriting partnership between English musicians John Lennon (9 October 1940 -- 8 December 1980) and Paul McCartney (born 18 June
1942) of the Beatles. It is one of the best known and most successful musical collaborations in history, with the Beatles selling over 600 million records,
tapes and CDs as of 2004. Between 1962 and 1969, the partnership published approximately 180 jointly credited songs, of which the vast majority were recorded by
the Beatles, forming the bulk of their catalogue.
</item 8>

<item 9>
In My Life
``In My Life ''is a song by the Beatles released on the 1965 album Rubber Soul, and credited to Lennon -- McCartney. The song originated with John Lennon, but
Paul McCartney and Lennon later disagreed over the extent of their respective contribution to that song, specifically the melody. George Martin contributed the
piano solo bridge. It is ranked 23rd on Rolling Stone's`` The 500 Greatest Songs of All Time'' as well as fifth on their list of the Beatles' 100 Greatest
Songs. The song placed second on CBC's 50 Tracks. Mojo magazine named it the best song of all time in 2000.
</item 9>

<item 10>
I Saw Her Standing There
Paul McCartney -- lead vocals, bass, handclaps John Lennon -- rhythm guitar, harmony vocals, handclaps George Harrison -- lead guitar, handclaps Ringo Starr --
drums, handclaps
</item 10>
=== END ITEM id=1907b628bbd90703 ===

=== ITEM id=db187eb6a58b1972 ===
Gold sentences and facts:
Sentence 0: Hydrogen gas was first artificially produced in the early 16th century, via the mixing of metals with acids. In 1766–81, Henry Cavendish was the first to recognize that hydrogen gas was a discrete substance, and that it produces water when burned, a property which later gave it its name: in Greek, hydrogen means "water-former".
  Fact 0.0: Hydrogen gas was first artificially produced in the early 16th century.
  Fact 0.1: Hydrogen gas was artificially produced via the mixing of metals with acids.
  Fact 0.2: In 1766–81, Henry Cavendish was the first to recognize that hydrogen gas was a discrete substance.
  Fact 0.3: Henry Cavendish recognized that hydrogen gas produces water when burned.
  Fact 0.4: The property of hydrogen producing water when burned later gave hydrogen its name.
  Fact 0.5: In Greek, hydrogen means "water-former".
Sentence 1: The Cavendish Professorship is one of the senior faculty positions in physics at the University of Cambridge. It was founded on 9 February 1871 alongside the famous Cavendish Laboratory, which was completed three years later. William Cavendish, 7th Duke of Devonshire endowed both the professorship and laboratory in honor of his relative, chemist and physicist Henry Cavendish.
  Fact 1.0: The Cavendish Professorship is one of the senior faculty positions in physics at the University of Cambridge.
  Fact 1.1: The Cavendish Professorship was founded on 9 February 1871.
  Fact 1.2: The Cavendish Professorship was founded alongside the Cavendish Laboratory.
  Fact 1.3: The Cavendish Laboratory was completed three years after the professorship was founded.
  Fact 1.4: William Cavendish, 7th Duke of Devonshire, endowed both the Cavendish Professorship and the Cavendish Laboratory.
  Fact 1.5: William Cavendish, 7th Duke of Devonshire, endowed them in honor of his relative Henry Cavendish.
  Fact 1.6: Henry Cavendish was a chemist and physicist.

Retrieved items:
<item 1>
Planck constant
The photoelectric effect is the emission of electrons (called "photoelectrons") from a surface when light is shone on it. It was first observed by Alexandre
Edmond Becquerel in 1839, although credit is usually reserved for Heinrich Hertz, who published the first thorough investigation in 1887. Another particularly
thorough investigation was published by Philipp Lenard in 1902. Einstein's 1905 paper discussing the effect in terms of light quanta would earn him the Nobel
Prize in 1921, when his predictions had been confirmed by the experimental work of Robert Andrews Millikan. The Nobel committee awarded the prize for his work
on the photo-electric effect, rather than relativity, both because of a bias against purely theoretical physics not grounded in discovery or experiment, and
dissent amongst its members as to the actual proof that relativity was real.
</item 1>

<item 2>
Photoelectric effect
In 1887, Heinrich Hertz discovered that electrodes illuminated with ultraviolet light create electric sparks more easily. In 1900, while studying black - body
radiation, the German physicist Max Planck suggested that the energy carried by electromagnetic waves could only be released in ``packets ''of energy. In 1905,
Albert Einstein published a paper advancing the hypothesis that light energy is carried in discrete quantized packets to explain experimental data from the
photoelectric effect. This model contributed to the development of quantum mechanics. In 1914, Robert Millikan's experiment supported Einstein's model of the
photoelectric effect. Einstein was awarded the Nobel Prize in 1921 for`` his discovery of the law of the photoelectric effect'', and Millikan was awarded the
Nobel Prize in 1923 for ``his work on the elementary charge of electricity and on the photoelectric effect ''.
</item 2>

<item 3>
Hydrogen
The nickel hydrogen battery was used for the first time in 1977 aboard the U.S. Navy's Navigation technology satellite-2 (NTS-2). For example, the ISS, Mars
Odyssey and the Mars Global Surveyor are equipped with nickel-hydrogen batteries. In the dark part of its orbit, the Hubble Space Telescope is also powered by
nickel-hydrogen batteries, which were finally replaced in May 2009, more than 19 years after launch, and 13 years over their design life.
</item 3>

<item 4>
Hydrogen
Throughout the universe, hydrogen is mostly found in the atomic and plasma states whose properties are quite different from molecular hydrogen. As a plasma,
hydrogen's electron and proton are not bound together, resulting in very high electrical conductivity and high emissivity (producing the light from the Sun and
other stars). The charged particles are highly influenced by magnetic and electric fields. For example, in the solar wind they interact with the Earth's
magnetosphere giving rise to Birkeland currents and the aurora. Hydrogen is found in the neutral atomic state in the interstellar medium. The large amount of
neutral hydrogen found in the damped Lyman-alpha systems is thought to dominate the cosmological baryonic density of the Universe up to redshift z=4.
</item 4>

<item 5>
Hydrogen
Hydrogen gas was first artificially produced in the early 16th century, via the mixing of metals with acids. In 1766–81, Henry Cavendish was the first to
recognize that hydrogen gas was a discrete substance, and that it produces water when burned, a property which later gave it its name: in Greek, hydrogen means
"water-former".
</item 5>

<item 6>
Hydrogen
Hydrogen poses a number of hazards to human safety, from potential detonations and fires when mixed with air to being an asphyxiant in its pure, oxygen-free
form. In addition, liquid hydrogen is a cryogen and presents dangers (such as frostbite) associated with very cold liquids. Hydrogen dissolves in many metals,
and, in addition to leaking out, may have adverse effects on them, such as hydrogen embrittlement, leading to cracks and explosions. Hydrogen gas leaking into
external air may spontaneously ignite. Moreover, hydrogen fire, while being extremely hot, is almost invisible, and thus can lead to accidental burns.
</item 6>

<item 7>
Robert Herman
Robert Herman (August 29, 1914 – February 13, 1997) was a United States scientist, best known for his work with Ralph Alpher in 1948-50, on estimating the
temperature of cosmic microwave background radiation from the Big Bang explosion.
</item 7>

<item 8>
Hydrogen
In 1671, Robert Boyle discovered and described the reaction between iron filings and dilute acids, which results in the production of hydrogen gas. In 1766,
Henry Cavendish was the first to recognize hydrogen gas as a discrete substance, by naming the gas from a metal-acid reaction "flammable air". He speculated
that "flammable air" was in fact identical to the hypothetical substance called "phlogiston" and further finding in 1781 that the gas produces water when
burned. He is usually given credit for its discovery as an element. In 1783, Antoine Lavoisier gave the element the name hydrogen (from the Greek ὑδρο- hydro
meaning "water" and -γενής genes meaning "creator") when he and Laplace reproduced Cavendish's finding that water is produced when hydrogen is burned.
</item 8>

<item 9>
Hydrogen
The first hydrogen-filled balloon was invented by Jacques Charles in 1783. Hydrogen provided the lift for the first reliable form of air-travel following the
1852 invention of the first hydrogen-lifted airship by Henri Giffard. German count Ferdinand von Zeppelin promoted the idea of rigid airships lifted by hydrogen
that later were called Zeppelins; the first of which had its maiden flight in 1900. Regularly scheduled flights started in 1910 and by the outbreak of World War
I in August 1914, they had carried 35,000 passengers without a serious incident. Hydrogen-lifted airships were used as observation platforms and bombers during
the war.
</item 9>

<item 10>
Oxygen
Oxygen was discovered independently by Carl Wilhelm Scheele, in Uppsala, in 1773 or earlier, and Joseph Priestley in Wiltshire, in 1774, but Priestley is often
given priority because his work was published first. The name oxygen was coined in 1777 by Antoine Lavoisier, whose experiments with oxygen helped to discredit
the then-popular phlogiston theory of combustion and corrosion. Its name derives from the Greek roots ὀξύς oxys, "acid", literally "sharp", referring to the
sour taste of acids and -γενής -genes, "producer", literally "begetter", because at the time of naming, it was mistakenly thought that all acids required oxygen
in their composition. Common uses of oxygen includes the production cycle of steel, plastics and textiles, brazing, welding and cutting of steels and other
metals, rocket propellant, in oxygen therapy and life support systems in aircraft, submarines, spaceflight and diving.
</item 10>
=== END ITEM id=db187eb6a58b1972 ===

=== ITEM id=45de504a4b5eaa02 ===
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
List of Major League Baseball career hits leaders
Pete Rose holds the Major League record for most career hits, with 4,256. Rose and Ty Cobb are the only players with 4,000 career hits. George Davis was the
first switch hitter to collect 2,000 hits, doing so during the 1902 season. Ichiro Suzuki is the current active leader.
</item 1>

<item 2>
Ichiro Suzuki
Ichiro Suzuki / ˈiːtʃɪroʊ suːˈzuːki / (鈴木一朗, Suzuki Ichirō, born October 22, 1973), often referred to mononymously as Ichiro (イチロー, Ichirō), is a Japanese
professional baseball outfielder. With 27 seasons combined in top - level professional leagues, he spent the bulk of his career with two teams: nine seasons
with the Orix Blue Wave of Nippon Professional Baseball (NPB) in Japan, where he began his career, and 12 with the Seattle Mariners of Major League Baseball
(MLB) in the United States. After playing for the Mariners, he played two and a half seasons in MLB with the New York Yankees before signing with the Miami
Marlins. Ichiro played three seasons with the Marlins before returning to the Mariners in 2018. Ichiro established a number of batting records, including MLB's
single - season record for hits with 262. He achieved 10 consecutive 200 - hit seasons, the longest streak by any player in history.
</item 2>

<item 3>
Lee Smith (baseball)
A native of Jamestown in Bienville Parish in north Louisiana, Smith was scouted by Buck O'Neil and drafted by the Cubs in the 1975 MLB Draft. Smith was an
intimidating figure on the pitcher's mound at 6 feet, 6 inches (1.98 m) and 265 pounds (120 kg) with a 95-mile per hour (150 km/h) fastball. In , Smith set a
National League (NL) record with 47 saves for the St. Louis Cardinals, and was runner-up for the league's Cy Young Award; it was the second of three times he
led the NL in saves, and he later led the American League (AL) once while with the Baltimore Orioles in . He also set the major league career record for games
finished (802), and his 1,022 career games pitched were the third-most in history when he retired; he still holds the team records for career saves for the Cubs
(180), and he also held the Cardinals record (160) until 2006.
</item 3>

<item 4>
Winning streak
The longest winning streak in Major League Baseball that does not include a tie is 22 games, achieved by the Cleveland Indians in 2017, which is also the
longest winning streak in the American League. The National League record for consecutive wins without a tie is 21 games, by the 1935 Chicago Cubs.
</item 4>

<item 5>
Phenomenal Smith
John Francis "Phenomenal" Smith (December 12, 1864 – April 3, 1952), born as John Francis Gammon, was an American professional baseball player and
player-manager from 1884 to 1905. He played eight seasons in Major League Baseball, principally as a pitcher, for six different clubs.
</item 5>

<item 6>
Loren Babe
The native of Pisgah, Iowa, was first signed by the New York Yankees in 1945 and was a longtime player and manager in the Bombers' minor league organization.
During his two seasons in Major League Baseball, he played for the Yankees and the Philadelphia Athletics. He was traded back to the Yankees after the 1953
season but did not play another major league game. He registered 85 hits in 382 at bats, yielding a .223 batting average. He batted left-handed, threw
right-handed, stood tall and weighed .
</item 6>

<item 7>
Batting average
Ty Cobb holds the record for highest career batting average with. 366, 9 points higher than Rogers Hornsby who has the second highest average in history at.
358. The record for lowest career batting average for a player with more than 2,500 at - bats belongs to Bill Bergen, a catcher who played from 1901 to 1911 and
recorded a. 170 average in 3,028 career at - bats. The modern - era record for highest batting average for a season is held by Napoleon Lajoie, who hit. 426 in
1901, the first year of play for the American League. The modern - era record for lowest batting average for a player that qualified for the batting title is
held by Rob Deer, who hit. 179 in 1991. While finishing six plate appearances short of qualifying for the batting title, Adam Dunn of the Chicago White Sox hit.
159 for the 2011 season, twenty points (and 11.2%) lower than the record. The highest batting average for a rookie was. 408 in 1911 by Shoeless Joe Jackson.
</item 7>

<item 8>
Josh Anderson (baseball)
Joshua Aaron Anderson (born August 10, 1982) is an American retired Major League Baseball (MLB) outfielder. He played college baseball at Eastern Kentucky
University and was drafted in the 4th round of the 2003 Major League Baseball Draft by the Houston Astros.
</item 8>

<item 9>
Lowell Palmer
Lowell Raymond Palmer (born August 18, 1947 in Sacramento, California) is a retired American Major League Baseball pitcher. The right-hander was drafted by the
Philadelphia Phillies in the 1st round (6th pick) of the 1966 amateur draft (Secondary Phase). He played for the Phillies (1969–1971), St. Louis Cardinals
(1972), Cleveland Indians (1972), and San Diego Padres (1974). Palmer was called up to the Phillies after posting a 36–17 record in 3 minor league seasons, with
534 strikeouts in 516 innings pitched, and made his major league debut on June 21, 1969.
</item 9>

<item 10>
List of Major League Baseball single-game grand slam leaders
Every team which had a player hit two grand slams won their milestone games. These games have resulted in other single - game MLB records being set due to the
extreme offensive performance. Lazzeri, for example, proceeded to hit a third home run in the game and finished with a total of eleven runs batted in, an
American League record. Fernando Tatís became the only player to hit two grand slams in the same inning, when he attained the milestone, slugging two in the
third inning for the St. Louis Cardinals on April 23, 1999. In achieving the feat, he also set a new major league record with eight runs batted in a single
inning.
</item 10>

<item 11>
Major League Baseball All-Star Game Most Valuable Player Award
and Ken Griffey Jr.), and another were brothers (Roberto Alomar and Sandy Alomar, Jr.). Mike Trout of the Los Angeles Angels of Anaheim became the first player
ever to win the MVP award in back - to - back years in the 86 - year history of the MLB All - Star Game when he accomplished the feat in both 2014 and 2015.
Alex Bregman of the Houston Astros is the most recent MLB All - Star Game MVP, winning the award in 2018. Only six players have won the MVP award in the only
All - Star Game in which they appeared; LaMarr Hoyt, Bo Jackson, J.D. Drew, Melky Cabrera, Eric Hosmer, and Alex Bregman.
</item 11>

<item 12>
1999 Major League Baseball draft
Pick Player Team Position School Josh Hamilton Tampa Bay Devil Rays OF Athens Drive HS (Raleigh, North Carolina) Josh Beckett Florida Marlins Spring HS (Spring,
Texas) Eric Munson Detroit Tigers University of Southern California Corey Myers Arizona Diamondbacks SS Desert Vista HS (Phoenix, Arizona) 5 B.J. Garbe
Minnesota Twins OF, P Moses Lake HS (Moses Lake, Washington) 6 Josh Girdley Montreal Expos Jasper HS (Jasper, Texas) 7 Kyle Snyder Kansas City Royals University
of North Carolina 8 Bobby Bradley Pittsburgh Pirates Wellington Community HS (Wellington, Florida) 9 Barry Zito Oakland Athletics University of Southern
California 10 Ben Sheets Milwaukee Brewers Northeast Louisiana University 11 Ryan Christianson Seattle Mariners Arlington HS (Riverside, California) 12 Brett
Myers Philadelphia Phillies Englewood Senior HS (Jacksonville, Florida) 13 Mike Paradis Baltimore Orioles Clemson University 14 Ty Howington Cincinnati Reds
Hudson's Bay HS (Vancouver, Washington) 15 Jason Stumm Chicago White Sox Centralia HS (Centralia, Washington) 16 Jason Jennings Colorado Rockies Baylor
University 17 Rick Asadoorian Boston Red Sox OF Northbridge HS (Whitinsville,
</item 12>

<item 13>
Curtis Granderson
Curtis Granderson Granderson with the Toronto Blue Jays in 2018 Toronto Blue Jays -- No. 18 Outfielder Born: (1981 - 03 - 16) March 16, 1981 (age 37) Blue
Island, Illinois Bats: Left Throws: Right MLB debut September 13, 2004, for the Detroit Tigers MLB statistics (through July 7, 2018) Batting average. 252 Hits
1,711 Home runs 328 Runs batted in 893 Runs 1,145 Stolen bases 152 Teams Detroit Tigers (2004 -- 2009) New York Yankees (2010 -- 2013) New York Mets (2014 --
2017) Los Angeles Dodgers (2017) Toronto Blue Jays (2018 -- present) Career highlights and awards 3 × All - Star (2009, 2011, 2012) Silver Slugger Award (2011)
AL RBI leader (2011) Roberto Clemente Award (2016) 2 × Marvin Miller Man of the Year Award (2009, 2016)
</item 13>

<item 14>
Chicago Cubs
Near the end of the first decade of the double-Bills' guidance, the Cubs won the NL pennant in 1929 and then achieved the unusual feat of winning a pennant
every three years, following up the 1929 flag with league titles in 1932, 1935, and 1938. Unfortunately, their success did not extend to the Fall Classic, as
they fell to their AL rivals each time. The '32 series against the Yankees featured Babe Ruth's "called shot" at Wrigley Field in Game 3. There were some
historic moments for the Cubs as well; In 1930, Hack Wilson, one of the top home run hitters in the game, had one of the most impressive seasons in MLB history,
hitting 56 home runs and establishing the current runs-batted-in record of 191. That 1930 club, which boasted six eventual Hall of Famers (Wilson, Gabby
Hartnett, Rogers Hornsby, George "High Pockets" Kelly, Kiki Cuyler and manager Joe McCarthy) established the current team batting average record of .309.
</item 14>

<item 15>
50 home run club
In Major League Baseball (MLB), the 50 home run club is the group of batters who have hit 50 or more home runs in a single season. Babe Ruth was the first to
achieve this, doing so in 1920. By reaching the milestone, he also became the first player to hit 30 and then 40 home runs in a single - season, breaking his
own record of 29 from the 1919 season. Ruth subsequently became the first player to reach the 50 home run club on four occasions, repeating the achievement in
1921, 1927 and 1928. He remained the only player to accomplish this until Mark McGwire and Sammy Sosa matched his feat in 1999 and 2001, respectively, thus
becoming the only players to achieve four consecutive 50 home run seasons. Barry Bonds hit the most home runs to join the club, collecting 73 in 2001. The most
recent player to reach the milestone is Giancarlo Stanton.
</item 15>

<item 16>
Great American Ball Park
Statistic Player (s) / Team First game vs. Pittsburgh Pirates First hit Ken Griffey Jr. (a double) First home run Reggie Sanders, Pirates First Reds home run
Austin Kearns, later in the same game First ceremonial first pitch George H.W. Bush First at - bat Kenny Lofton (a ground out)
</item 16>

<item 17>
Miguel Cabrera
José Miguel Cabrera Torres (born April 18, 1983), commonly known as Miguel Cabrera and nicknamed "Miggy", is a Venezuelan professional baseball player. He is
the first baseman for the Detroit Tigers of Major League Baseball (MLB). Since his debut in 2003 he has been a two-time American League (AL) Most Valuable
Player (MVP) award winner, a four-time AL batting champion, and an 11-time MLB All-Star. He has played at first and third base for most of his major league
career, but primarily played left and right field before 2006. He claimed the 17th MLB Triple Crown in 2012, the first to do so in 45 seasons.
</item 17>

<item 18>
Ichiro Suzuki
Between his major league career in both Japan and the United States, Ichiro has the most hits by any player in top - tier professional leagues. He also has
recorded the most hits of all Japanese born players in MLB history.
</item 18>

<item 19>
Elston Howard
Elston Howard Catcher / Left fielder Born: (1929 - 02 - 23) February 23, 1929 St. Louis, Missouri Died: December 14, 1980 (1980 - 12 - 14) (aged 51) New York
City, New York Batted: Right Threw: Right MLB debut April 14, 1955, for the New York Yankees Last MLB appearance September 29, 1968, for the Boston Red Sox MLB
statistics Batting average. 274 Home runs 167 Runs batted in 762 Teams As player New York Yankees (1955 -- 1967) Boston Red Sox (1967 -- 1968) As coach New York
Yankees (1969 -- 1979) Career highlights and awards 12 × All - Star (1957, 1958, 19592 -- 1965) 6 × World Series champion (1956, 1958, 1961, 1962, 1977, 1978)
AL MVP (1963) 2 × Gold Glove Award (1963, 1964) New York Yankees # 32 retired
</item 19>

<item 20>
List of Major League Baseball all-time leaders in home runs by pitchers
Wes Ferrell holds the all - time Major League Baseball record for home runs hit while playing the position of pitcher. He hit 37 as a pitcher. Baseball Hall of
Famers Bob Lemon and Warren Spahn are tied for second with 35 career home runs apiece. Red Ruffing, Earl Wilson, and Don Drysdale are the only other pitchers to
hit at least 25 home runs. Jack Stivetts hit a total of 35 home runs in his playing career, 21 as a pitcher.
</item 20>

<item 21>
Brandon Phillips
Brandon Phillips Phillips in 2011 Free agent Second baseman Born: (1981 - 06 - 28) June 28, 1981 (age 37) Raleigh, North Carolina Bats: Right Throws: Right MLB
debut September 13, 2002, for the Cleveland Indians MLB statistics (through September 5, 2018) Batting average. 275 Hits 2,029 Home runs 211 Runs batted in 951
Stolen bases 209 Runs 1,004 Teams Cleveland Indians (2002 -- 2005) Cincinnati Reds (2006 -- 2016) Atlanta Braves (2017) Los Angeles Angels (2017) Boston Red Sox
(2018) Career highlights and awards World Series champion (2018) 3 × All - Star (2010, 2011, 2013) 4 × Gold Glove Award (2008, 2010, 2011, 2013) Silver Slugger
Award (2011) Fielding Bible Award (2008) 30 -- 30 club (2007)
</item 21>

<item 22>
Jim Wilson (first baseman)
He was released by the Indians following the 1986 season. After a brief tour in the Minnesota Twins organization, Wilson signed as a free agent with the Seattle
Mariners on March 1, 1988, playing five games for them in the 1989 season.
</item 22>

<item 23>
Derek Jeter
310 Hits 3,465 Home runs 260 Runs batted in 1,311 Teams New York Yankees (1995 -- 2014) Career highlights and awards 14 × All - Star (1998 -- 2002, 2004, 2006
-- 2012, 2014) 5 × World Series champion (1996, 1998 -- 2000, 2009) World Series MVP (2000) AL Rookie of the Year (1996) 5 × Gold Glove Award (2004 -- 2006,
2009 -- 2010) 5 × Silver Slugger Award (2006 -- 2009, 2012) 2 × AL Hank Aaron Award (2006, 2009) Roberto Clemente Award (2009) New York Yankees No. 2 retired
New York Yankees captain (2003 -- 2014)
</item 23>

<item 24>
Fernando Tatís
Tatís had the best season of his career in 1999 with the St. Louis Cardinals. He hit 34 home runs with 107 RBIs and 21 stolen bases, with a. 298 batting
average. On April 23, 1999, Tatís made baseball history when he hit two grand slams in one inning. As of 2017, he is still the only batter in MLB history to
accomplish this. Tatís hit both of his grand slams against the pitcher Chan Ho Park of the Los Angeles Dodgers. With his home run feat, Tatís also set a Major
League record with eight runs batted in during a single inning.
</item 24>

<item 25>
Billy Williams
Billy Williams Williams in 2013 Left fielder Born: (1938 - 06 - 15) June 15, 1938 (age 80) Whistler, Alabama Batted: Left Threw: Right MLB debut August 6, 1959,
for the Chicago Cubs Last MLB appearance October 2, 1976, for the Oakland Athletics MLB statistics Batting average. 290 Hits 2,711 Home runs 426 Runs batted in
1,475 Teams Chicago Cubs (1959 -- 1974) Oakland Athletics (1975 -- 1976) Career highlights and awards 6 × All - Star (19622, 1964, 1965, 1968, 1972, 1973) NL
Rookie of the Year (1961) NL batting champion (1972) Chicago Cubs # 26 retired Member of the National Baseball Hall of Fame Induction Vote 85.71% (sixth ballot)
</item 25>

<item 26>
List of Major League Baseball career strikeouts by batters leaders
Reggie Jackson holds the record for the most career strikeouts by a batter with 2,597. Jim Thome (2,548), Adam Dunn (2,379), Sammy Sosa (2,306), Alex Rodriguez
(2,287) and Andres Galarraga (2,003) are the only other hitters to strikeout over 2,000 times.
</item 26>

<item 27>
Little League Baseball
1971: The aluminum baseball bat is first used. It was partly developed by Little League Baseball. Lloyd McClendon of Gary, Indiana, dominates the Little League
World Series, hitting five home runs in five at - bats. He later played in the Major Leagues and become the first Little League graduate to manage an MLB club
with the Pittsburgh Pirates.
</item 27>

<item 28>
List of Major League Baseball career home run leaders
Barry Bonds holds the Major League Baseball home run record with 762. He passed Hank Aaron, who is currently second with 755, on August 7, 2007. The only other
player to have hit 700 or more is Babe Ruth with 714. Alex Rodriguez (696), Willie Mays (660), Ken Griffey, Jr. (630), Albert Pujols (626), Jim Thome (612), and
Sammy Sosa (609) are the only other players to have hit 600 or more.
</item 28>

<item 29>
No-hitter
There have been two postseason no - hitters in MLB history, one by a pitcher from each league. For the AL, on October 8, 1956, Don Larsen of the New York
Yankees threw a perfect game in Game 5 of that year's World Series against the Brooklyn Dodgers. The feat had nearly been accomplished nine years earlier by the
Yankees' Bill Bevens, who came within one out of a no - hitter (though not a perfect game) against the Brooklyn Dodgers in Game 4 of the 1947 World Series, only
to lose the game on a pinch - hit double by Cookie Lavagetto. There have been other one - hitters in the World Series, with the lone hit coming earlier in the
game than in Bevens' effort. On October 6, 2010, Roy Halladay of the Philadelphia Phillies, in the first postseason appearance of his career, threw the second
no - hitter in postseason history, and first in the NL, in Game 1 of the Phillies' NLDS against the Cincinnati Reds.
</item 29>

<item 30>
Home run
Other legendary home run hitters include Jimmie Foxx, Mel Ott, Ted Williams, Mickey Mantle (who on September 10, 1960, mythically hit ``the longest home run
ever ''at an estimated distance of 643 feet (196 m), although this was measured after the ball stopped rolling), Reggie Jackson, Harmon Killebrew, Ernie Banks,
Mike Schmidt, Dave Kingman, Sammy Sosa (who hit 60 or more home runs in a season 3 times), Ken Griffey, Jr. and Eddie Mathews. In 1987, Joey Meyer of the Denver
Zephyrs hit the longest verifiable home run in professional baseball history. The home run was measured at a distance of 582 feet (177 m) and was hit inside
Denver's Mile High Stadium. Major League Baseball's longest verifiable home run distance is about 575 feet (175 m), by Babe Ruth, to straightaway center field
at Tiger Stadium (then called Navin Field and before the double - deck), which landed nearly across the intersection of Trumbull and Cherry.
</item 30>

<item 31>
List of Major League Baseball single-game home run leaders
Writers of Sporting News described hitting four home runs in a single Major League Baseball (MLB) game as ``baseball's greatest single - game accomplishment ''.
Eighteen players have accomplished the feat to date, the most recent being J.D. Martinez of the Arizona Diamondbacks on September 4, 2017 against the Los
Angeles Dodgers. No player has done this more than once in his career and no player has ever hit more than four in a game. Bobby Lowe was the first to hit four
home runs in a single game, doing so on May 30, 1894. Fans were reportedly so excited that they threw $160 in silver coins ($4,400 today) onto the field after
his fourth home run.
</item 31>

<item 32>
List of milestone home runs by Barry Bonds
In baseball, the home run is one of the most popular aspects of the game. Thus, the career record for home runs is among the most important and respected
records in baseball. The road to this record has been closely followed and each additional home run Bonds hits extends the current record further. On August 7,
2007, Barry Bonds became the major leagues' career home run champion by hitting his 756th career home run, which surpassed Hank Aaron's total. the ball was
caught by Pistolay.
</item 32>

<item 33>
Barry Bonds
298 Home runs 762 Hits 2,935 Runs batted in 1,996 Stolen bases 514 Teams Pittsburgh Pirates (1986 -- 1992) San Francisco Giants (1993 -- 2007) Career highlights
and awards 14 × All - Star (1990, 1992 -- 1998, 2000 -- 2004, 2007) 7 × NL MVP (1990, 1992, 1993, 2001 -- 2004) 8 × Gold Glove Award (1990 -- 1994, 1996 --
1998) 12 × Silver Slugger Award (1990 -- 1994, 1996, 1997, 2000 -- 2004) 3 × NL Hank Aaron Award (2001, 2002, 2004) 2 × NL batting champion (2002, 2004) 2 × NL
home run leader (1993, 2001) NL RBI leader (1993) MLB records 762 career home runs 73 home runs in a season 2,558 career walks 688 career intentional walks
</item 33>

<item 34>
Roberto Clemente
317 Hits 3,000 Home runs 240 Runs batted in 1,305 Teams Pittsburgh Pirates (1955 -- 1972) Career highlights and awards 15 × All - Star (1960 -- 1967, 1969 --
1972) 2 × World Series champion (1960, 1971) NL MVP (1966) World Series MVP (1971) 12 × Gold Glove Award (1961 -- 1972) 4 × NL batting champion (1961, 1964,
1965, 1967) Pittsburgh Pirates # 21 retired Member of the National Baseball Hall of Fame Induction 1973 Vote 92.7% (first ballot)
</item 34>

<item 35>
Jim Delsing
His first professional contract was at the age of 16 in 1942 with Green Bay in the Wisconsin State League; he would spend five seasons in the minor leagues.
During his career, which spanned 822 games over 10 seasons, he played for the Chicago White Sox, New York Yankees, St. Louis Browns (whom he was playing for
when he pinch ran for Gaedel), Detroit Tigers, and Kansas City Athletics. His best year with the bat was in 1953, when he hit .288 with 11 home runs.
</item 35>

<item 36>
Roberto Clemente
317 Hits 3,000 Home runs 240 Runs batted in 1,305 Teams Pittsburgh Pirates (1955 -- 1972) Career highlights and awards 15 × All - Star (1960 -- 1967, 1969 --
1972) 2 × World Series champion (1960, 1971) NL MVP (1966) World Series MVP (1971) 12 × Gold Glove Award (1961 -- 1972) 4 × NL batting champion (1961, 1964,
1965, 1967) Pittsburgh Pirates # 21 retired Member of the National Baseball Hall of Fame Inducted 1973 Vote 92.7% (first ballot)
</item 36>

<item 37>
Chicago Cubs
Hack Wilson set a record of 56 home-runs and 190 runs-batted-in in 1930, breaking Lou Gehrig's MLB record of 176 RBI. (In 1999, a long-lost extra RBI mistakenly
credited to Charlie Grimm had been found by Cooperstown researcher Cliff Kachline and verified by historian Jerome Holtzman, increasing the record number to
191.) As of 2014 the record still stands, with no serious threats coming since Gehrig (184) and Hank Greenberg (183) in the same era. The closest anyone has
come to the mark in the last 75 years was Manny Ramirez's 165 RBI in 1999. In addition to the RBI record, Wilson 56 home-runs stood as the National League
record until 1998, when Sammy Sosa and Mark McGwire hit 66 and 70, respectively. Wilson was named "Most Useful" player that year by the Baseball Writers'
Association of America, as the official N.L. Most Valuable Player Award was not awarded until the next season.
</item 37>

<item 38>
List of Major League Baseball career home run leaders
Barry Bonds holds the Major League Baseball home run record with 762. He passed Hank Aaron, who is currently second with 755, on August 7, 2007. The only other
player to have hit 700 or more is Babe Ruth with 714. Alex Rodriguez (696), Willie Mays (660), Ken Griffey, Jr. (630), Albert Pujols (613), Jim Thome (612), and
Sammy Sosa (609) are the only other players to have hit 600 or more.
</item 38>

<item 39>
List of Major League Baseball longest winning streaks
The 1916 New York Giants hold the record for the longest unbeaten streak in MLB history at 26, with a tie in - between the 14th and 15th win. The record for the
longest winning streak by an American League team is held by the 2017 Cleveland Indians at 22. The Chicago Cubs franchise has won 21 games twice, once in 1880
when they were the Chicago White Stockings and once in 1935.
</item 39>

<item 40>
John Wehner
John Wehner Utility player Born: (1967 - 06 - 29) June 29, 1967 (age 50) Pittsburgh, Pennsylvania Batted: Right Threw: Right MLB debut July 17, 1991, for the
Pittsburgh Pirates Last MLB appearance July 27, 2001, for the Pittsburgh Pirates MLB statistics Batting average. 249 Home runs Runs batted in 54 Teams
Pittsburgh Pirates (1991 -- 1996) Florida Marlins (1997 -- 1998) Pittsburgh Pirates (1999 -- 2001) Career highlights and awards World Series Championship (1997)
Hit the final home run and recorded the final out in Three Rivers Stadium MLB record 99 consecutive games without an error at 3rd base
</item 40>

<item 41>
Tim Scott (baseball)
Drafted by the Los Angeles Dodgers in the 2nd round of the 1984 MLB amateur draft, Scott made his Major League Baseball debut with the San Diego Padres on June
25, 1991. His final game in the major leagues came on July 2, 1997. His first professional season was in 1984, playing for Los Angeles' rookie league Great
Falls Dodgers. He played his last professional season in 2001, playing for the New York Yankees' Triple-A Columbus Clippers.
</item 41>

<item 42>
Yankee Stadium
Before the official Opening Day against the Cleveland Indians on April 16, 2009, the Yankees hosted a two - game exhibition series at the stadium in early April
against the Chicago Cubs. Grady Sizemore of the Indians was the first player to hit a grand slam off of Yankee pitcher Dámaso Marte. The Indians and 2008 Cy
Young Award winner Cliff Lee spoiled the opening of the new stadium by winning 10 -- 2. Before the Yankees went to bat for the first time, the bat that Babe
Ruth used to hit his first home run at the old Yankee Stadium in 1923 was placed momentarily on home plate. Jorge Posada hit the first Yankee home run in the
new ballpark hitting his off Lee in the same game. Russell Branyan, while playing for the Seattle Mariners, was the first player to hit a home run off of the
Mohegan Sun Restaurant in center field.
</item 42>

<item 43>
List of Major League Baseball longest winning streaks
The 1916 New York Giants hold the record for the longest unbeaten streak in MLB history at 26 wins. The second - longest winning streak is 22 by the 2017
Cleveland Indians, which is still ongoing and the American League record. The Chicago Cubs franchise has won 21 games twice, once in 1880 when they were the
Chicago White Stockings and once in 1935.
</item 43>

<item 44>
List of Major League Baseball single-game hits leaders
43 different players have recorded at least six hits in an extra-inning Major League Baseball (MLB) game to date. Only Jimmie Foxx has accomplished the feat
more than once in his career and no player has ever amassed more than nine hits in a game, with Johnny Burnett holding that distinction. Kirby Puckett is the
only player to collect six hits in both a nine - inning and an extra-inning game.
</item 44>

<item 45>
Chicago Cubs
In June, 1998 Sammy Sosa exploded into the pursuit of Roger Maris' home run record. Sosa had 13 home runs entering the month, representing less than half of
Mark McGwire's total. Sosa had his first of four multi-home run games that month on June 1, and went on to break Rudy York's record with 20 home runs in the
month, a record that still stands. By the end of his historic month, the outfielder's 33 home runs tied him with Ken Griffey, Jr. and left him only four behind
McGwire's 37. Sosa finished with 66 and won the NL MVP Award.
</item 45>

<item 46>
Mike Trout
He started his professional career in 2009 playing for the Arizona Angels of the rookie - level Arizona League, hitting. 360 with a. 418 OBP and. 506 SLG with
one home run, 25 runs batted in (RBIs), and 13 stolen bases in 187 plate appearances over 39 games. He was beaten out in being named AZL Most Valuable Player by
Cody Decker. He finished the season playing for the Cedar Rapids Kernels of the Class A Midwest League, hitting. 267 over 20 plate appearances in five games.
</item 46>

<item 47>
Buster Posey
308 Hits 1,160 Home runs 128 Runs batted in 594 Teams San Francisco Giants (2009 -- present) Career highlights and awards 5 × All - Star (2012, 2013, 2015 --
2017) 3 × World Series champion (2010, 2012, 2014) NL MVP (2012) NL Rookie of the Year (2010) 3 × Silver Slugger Award (2012, 2014, 2015) Gold Glove Award
(2016) NL Hank Aaron Award (2012) NL Comeback Player of the Year (2012) NL batting champion (2012) Golden Spikes Award (2008) Dick Howser Trophy (2008) Medals
(hide) Men's baseball Representing United States World Baseball Classic 2017 Los Angeles Team
</item 47>

<item 48>
Chicago Cubs
On October 1, 1932, in game three of the World Series between the Cubs and the New York Yankees, Babe Ruth allegedly stepped to the plate, pointed his finger to
Wrigley Field's center field bleachers and hit a long home run to center. There is speculation as to whether the "facts" surrounding the story are true or not,
but nevertheless Ruth did help the Yankees secure a World Series win that year and the home run accounted for his 15th and last home run in the post season
before he retired in 1935.
</item 48>

<item 49>
Municipal Stadium (Kansas City, Missouri)
After the 1972 baseball season, the Royals moved to Royals Stadium in the Truman Sports Complex. The Royals won the final game (and event) at Municipal Stadium,
a 4 -- 0 win over the Texas Rangers on October 4, 1972, in also the final Major League game managed by Hall of Famer Ted Williams. Amos Otis scored the final
run in Municipal Stadium history and Ed Kirkpatrick had the final hit. Four days prior Gene Tenace of the Oakland A's hit the final home run, and John Mayberry
hit the final Royals home run the night before.
</item 49>

<item 50>
Aroldis Chapman
Aroldis Chapman Chapman pitching for the New York Yankees in 2016 New York Yankees -- No. 54 Relief pitcher Born: (1988 - 02 - 28) February 28, 1988 (age 30)
Holguín Province, Cuba Bats: Left Throws: Left MLB debut August 31, 2010, for the Cincinnati Reds MLB statistics (through August 14, 2018) Win -- loss record 30
-- 24 Earned run average 2.20 Strikeouts 789 Saves 235 WHIP 1.01 Teams Cincinnati Reds (2010 -- 2015) New York Yankees (2016) Chicago Cubs (2016) New York
Yankees (2017 -- present) Career highlights and awards 5 × All - Star (2012 -- 2015, 2018) World Series champion (2016) MLB records Fastest pitch in MLB history
-- 105.1 miles per hour (169.1 km / h) Fastest MLB pitcher to reach 500 strikeouts Medals (hide) Men's Baseball Representing Cuba Pan American Games 2007 Rio de
Janeiro Team Baseball World Cup 2007 Taipei Team
</item 50>
=== END ITEM id=45de504a4b5eaa02 ===

=== ITEM id=6fb7dcf3d6e595be ===
Gold sentences and facts:
Sentence 0: A facelift was designed through late 2010 and patented on 7 January 2011 under design registration number 001845801 - 0004. The facelift was unveiled at the March 2012 Geneva Motor Show with new wheels, interior colors, new head and tail lamps and new grilles. New LED running lights were introduced as well. The F Sport was introduced, with a honeycomb grille, 8 - speed automatic transmission, and a unique sporty interior. In the US, the new model uses the Lexus Enform telematics system, which includes the Safety Connect SOS system and Shazam tagging. Sales began worldwide in April 2012 for the RX 350 and RX 450h, with sales for the F - Sport variants starting in July of the same year.
  Fact 0.0: A facelift was designed through late 2010.
  Fact 0.1: The facelift was patented on 7 January 2011.
  Fact 0.2: The facelift was patented under design registration number 001845801 - 0004.
  Fact 0.3: The facelift was unveiled at the March 2012 Geneva Motor Show.
  Fact 0.4: The facelift came with new wheels, interior colors, new head and tail lamps and new grilles.
  Fact 0.5: New LED running lights were introduced with the facelift.
  Fact 0.6: The F Sport was introduced.
  Fact 0.7: The F Sport has a honeycomb grille, an 8 - speed automatic transmission, and a unique sporty interior.
  Fact 0.8: In the US, the new model uses the Lexus Enform telematics system.
  Fact 0.9: The Lexus Enform telematics system includes the Safety Connect SOS system and Shazam tagging.
  Fact 0.10: Sales of the RX 350 and RX 450h began worldwide in April 2012.
  Fact 0.11: Sales of the F - Sport variants started in July 2012.
Sentence 1: Scion is a discontinued marque of Toyota that started in 2003. It was designed as an extension of its efforts to appeal towards younger customers. The Scion brand primarily featured sports compact vehicles (primarily badge engineered from Toyota's international models), a simplified "pure price" model, and eschewed trim levels in favor of offering a single trim for each vehicle with a range of factory and aftermarket options for buyers to choose from to personalize their vehicle. The "Scion" name, meaning the descendant of a family or heir, refers both to the brand's cars and their owners. The brand first soft launched in the United States at selected Toyota dealers in the state of California in June 2003, before expanding nationwide by February 2004. In 2010, Scion expanded into Canada. In an effort to target the generation Y demographic, Scion primarily relied on guerrilla and viral marketing techniques.
  Fact 1.0: Scion is a discontinued marque of Toyota.
  Fact 1.1: Scion started in 2003.
  Fact 1.2: Scion was designed as an extension of Toyota's efforts to appeal towards younger customers.
  Fact 1.3: The Scion brand primarily featured sports compact vehicles.
  Fact 1.4: The Scion sports compact vehicles were primarily badge engineered from Toyota's international models.
  Fact 1.5: The Scion brand featured a simplified 'pure price' model.
  Fact 1.6: The Scion brand eschewed trim levels in favor of offering a single trim for each vehicle.
  Fact 1.7: The Scion brand offered a range of factory and aftermarket options for buyers to personalize their vehicle.
  Fact 1.8: The 'Scion' name means the descendant of a family or heir.
  Fact 1.9: The 'Scion' name refers both to the brand's cars and their owners.
  Fact 1.10: The Scion brand first soft launched in the United States at selected Toyota dealers in California in June 2003.
  Fact 1.11: The Scion brand expanded nationwide in the United States by February 2004.
  Fact 1.12: Scion expanded into Canada in 2010.
  Fact 1.13: To target the generation Y demographic, Scion primarily relied on guerrilla and viral marketing techniques.
Sentence 2: Some buyers lamented the small size of the first Japanese compacts, and both Toyota and Nissan (then known as Datsun) introduced larger cars such as the Toyota Corona Mark II, the Toyota Cressida, the Mazda 616 and Datsun 810, which added passenger space and amenities such as air conditioning, power steering, AM-FM radios, and even power windows and central locking without increasing the price of the vehicle. A decade after the 1973 oil crisis, Honda, Toyota and Nissan, affected by the 1981 voluntary export restraints, opened US assembly plants and established their luxury divisions (Acura, Lexus and Infiniti, respectively) to distinguish themselves from their mass-market brands.
  Fact 2.0: Some buyers lamented the small size of the first Japanese compacts.
  Fact 2.1: Toyota and Nissan (then known as Datsun) introduced larger cars such as the Toyota Corona Mark II, the Toyota Cressida, the Mazda 616 and the Datsun 810.
  Fact 2.2: These larger cars added passenger space and amenities such as air conditioning, power steering, AM-FM radios, and even power windows and central locking.
  Fact 2.3: These larger cars added these amenities without increasing the price of the vehicle.
  Fact 2.4: A decade after the 1973 oil crisis, Honda, Toyota and Nissan were affected by the 1981 voluntary export restraints.
  Fact 2.5: Honda, Toyota and Nissan opened US assembly plants.
  Fact 2.6: Honda, Toyota and Nissan established their luxury divisions (Acura, Lexus and Infiniti, respectively).
  Fact 2.7: The luxury divisions were established to distinguish Honda, Toyota and Nissan from their mass-market brands.

Retrieved items:
<item 1>
Infiniti J30
The Infiniti J30, or Nissan Leopard J Ferie in Japan, was a rear wheel drive luxury car. The J30 went into production on April 7, 1992 as a 1993 model to
replace the M30 (which was a coupe), and was launched in the United States after its competitor, the Lexus GS. The car was designed to slot between the smaller
G20 and the larger Q45, as Infiniti's first mid-size sedan to compete directly with the Acura Legend. Also, it was fairly small but featured rounded styling
uncharacteristic of the crowded executive car class, that is now reminiscent of a four-door coupé. Chief designer for the J30 was Jerry Hirshberg, president of
Nissan Design International (NDI) and exterior designer Doug Wilson in 1988-1989. Design work was frozen in 1989. In a promotional video produced in 1994, it
was referred to as a "personal luxury sedan" as attempt to define it as a four-door coupé. It has the round looks of the Nissan Altima/Bluebird U13.
</item 1>

<item 2>
Acura MDX
The Acura MDX, or Honda MDX as known in Japan and Australia (only the first generation was imported), is a mid-size three-row luxury crossover, produced by the
Japanese automaker Honda under its Acura luxury nameplate since 2000. The alphanumeric moniker stands for "Multi-Dimensional luxury". According to Honda, the
MDX is the best-selling three-row luxury crossover of all time, with cumulative U.S. sales expected to surpass 700,000 units before the end of 2014. It has
ranked as the second-best selling luxury crossover after the Lexus RX, which offers only two rows of seats.
</item 2>

<item 3>
Acura RL
The Acura RL is a mid-sized / executive luxury car that was manufactured by the Acura division of Honda for the 1996–2012 model years over two generations. The
RL was the flagship of the marque, having succeeded the Acura Legend, and was replaced in 2013 by the Acura RLX. All models of the Legend, RL and RLX lines have
been adapted from the Japanese domestic market Honda Legend. The model name "RL" is an abbreviation for "Refined Luxury."
</item 3>

<item 4>
Lexus RX
A facelift was designed through late 2010 and patented on 7 January 2011 under design registration number 001845801 - 0004. The facelift was unveiled at the
March 2012 Geneva Motor Show with new wheels, interior colors, new head and tail lamps and new grilles. New LED running lights were introduced as well. The F
Sport was introduced, with a honeycomb grille, 8 - speed automatic transmission, and a unique sporty interior. In the US, the new model uses the Lexus Enform
telematics system, which includes the Safety Connect SOS system and Shazam tagging. Sales began worldwide in April 2012 for the RX 350 and RX 450h, with sales
for the F - Sport variants starting in July of the same year.
</item 4>

<item 5>
Nissan Rogue
Nissan Rogue 2014 S AWD Overview Production 2013 -- present Assembly Smyrna, Tennessee, United States (Nissan USA) Designer Keisuke Otsuki Body and chassis
Platform Nissan CMF platform (CMF - CD) Related Nissan Rogue Nissan Qashqai Renault Koleos Powertrain Engine Petrol 2.0 L MR20DD 143 hp (106 kW) I4 (144 hp for
X-Trail Hybrid) 2.5 L QR25DE 170 hp (126 kW) I4 Diesel 2.0 L 177 bhp (130kW) I4) 1.6 L Y9M 130 bhp (96 kW) I4 Transmission 6 - speed manual 6 - speed automatic
CVT Dimensions Wheelbase 2,705 mm (106.5 in) Length 4,641 mm (182.7 in) Width 1,820 mm (71.65 in) Height 1,709 mm (67.3 in) Chronology Predecessor Nissan
Qashqai + 2 (7 passenger models only)
</item 5>

<item 6>
Acura RDX
Second generation Acura RDX 2013 Acura RDX Overview Production Mar 2012 -- present Model years 2013 -- present Assembly East Liberty, Ohio, United States East
Liberty Auto Plant Powertrain Engine 3.0 L J30Y1 V6 (China Only) 3.5 L J35Y V6 Transmission 6 - speed automatic Dimensions Wheelbase 105.7 inches (9 foot 6
inches Length 183.7 inches (16 ft 7 inches Width 73 inches (6 foot 7 inches) Height 64.2 inches (5 foot 8 inches Curb weight 3,717 lb (1,686 kg) (FWD) 3,838 lb
(1,741 kg) (AWD)
</item 6>

<item 7>
Acura ZDX
The Acura ZDX is a mid-size luxury crossover SUV developed by Honda for its upmarket brand Acura. The car was originally scheduled to be called the Acura MSX.
The ZDX debuted at the 2009 New York International Auto Show on April 8, 2009. The vehicle was also the first to be completely designed at Acura's southern
California design studio in Torrance.
</item 7>

<item 8>
Acura RLX
The Acura RLX is a full-size luxury sedan manufactured by Honda and sold under their Acura division, released in 2013. Succeeding the Acura RL, the RLX offers
two versions, a front-wheel drive base model equipped with Acura's Precision All-Wheel Steer (P-AWS) four-wheel steering system, and a hybrid variant featuring
SH-AWD that serves as Acura's flagship. The JDM version, the Honda Legend, is only offered with the SH-AWD powertrain.
</item 8>

<item 9>
1973 oil crisis
Some buyers lamented the small size of the first Japanese compacts, and both Toyota and Nissan (then known as Datsun) introduced larger cars such as the Toyota
Corona Mark II, the Toyota Cressida, the Mazda 616 and Datsun 810, which added passenger space and amenities such as air conditioning, power steering, AM-FM
radios, and even power windows and central locking without increasing the price of the vehicle. A decade after the 1973 oil crisis, Honda, Toyota and Nissan,
affected by the 1981 voluntary export restraints, opened US assembly plants and established their luxury divisions (Acura, Lexus and Infiniti, respectively) to
distinguish themselves from their mass-market brands.
</item 9>

<item 10>
Acura RL
The first-generation Acura RL was a rebadged version of the third-generation Honda Legend, and was first introduced to the North American market in 1996, to
replace the second-generation Acura Legend. The second-generation Acura RL was a rebadged version of the fourth-generation Honda Legend, introduced to the North
American market in September 2004, as a 2005 model. This iteration of the RL received an extensive mid-generational facelift for the 2009 model year, and a
further update for 2011. The third-generation debuted for the 2014 model year as the Acura RLX.
</item 10>
=== END ITEM id=6fb7dcf3d6e595be ===

=== ITEM id=0e7af11d18c8ab88 ===
Gold sentences and facts:
Sentence 0: The Right Stuff Records is a reissue record label that was part of EMI, which is now owned by Universal Music Group and is based out of Santa Monica, California.
  Fact 0.0: The Right Stuff Records is a reissue record label.
  Fact 0.1: The Right Stuff Records was part of EMI.
  Fact 0.2: EMI is now owned by Universal Music Group.
  Fact 0.3: The Right Stuff Records is based out of Santa Monica, California.
Sentence 1: Around the start of the 20th century, a growing population of Asian Americans lived in or near Santa Monica and Venice. A Japanese fishing village was located near the Long Wharf while small numbers of Chinese lived or worked in both Santa Monica and Venice. The two ethnic minorities were often viewed differently by White Americans who were often well-disposed towards the Japanese but condescending towards the Chinese. The Japanese village fishermen were an integral economic part of the Santa Monica Bay community.
  Fact 1.0: Around the start of the 20th century, a growing population of Asian Americans lived in or near Santa Monica and Venice.
  Fact 1.1: A Japanese fishing village was located near the Long Wharf.
  Fact 1.2: Small numbers of Chinese lived or worked in both Santa Monica and Venice.
  Fact 1.3: White Americans were often well-disposed towards the Japanese.
  Fact 1.4: White Americans were often condescending towards the Chinese.
  Fact 1.5: The Japanese and Chinese were often viewed differently by White Americans.
  Fact 1.6: The Japanese village fishermen were an integral economic part of the Santa Monica Bay community.
Sentence 2: Sony Music Entertainment Inc. (sometimes known as Sony Music or by the initials, SME) is an American music corporation managed and operated by Sony Corporation of America (SCA), a subsidiary of Japanese conglomerate Sony Corporation. In 1929, the enterprise was first founded as American Record Corporation (ARC) and, in 1938, was renamed Columbia Recording Corporation, following ARC's acquisition by CBS. In 1966, the company was reorganized to become CBS Records. In 1987, Sony Corporation of Japan bought the company, and in 1991, renamed it SME. It is the world's second largest recorded music company, after Universal Music Group.
  Fact 2.0: Sony Music Entertainment Inc. (sometimes known as Sony Music or SME) is an American music corporation.
  Fact 2.1: Sony Music is managed and operated by Sony Corporation of America (SCA).
  Fact 2.2: SCA is a subsidiary of Japanese conglomerate Sony Corporation.
  Fact 2.3: In 1929, the enterprise was first founded as American Record Corporation (ARC).
  Fact 2.4: In 1938, ARC was renamed Columbia Recording Corporation, following ARC's acquisition by CBS.
  Fact 2.5: In 1966, the company was reorganized to become CBS Records.
  Fact 2.6: In 1987, Sony Corporation of Japan bought the company.
  Fact 2.7: In 1991, Sony renamed the company SME.
  Fact 2.8: SME is the world's second largest recorded music company, after Universal Music Group.
Sentence 3: Långa nätter is the debut album by singer-songwriter Melissa Horn, released April 30, 2008, on Sony Music Entertainment. It was produced by Lasse Englund and Jan Radesjö. The album features the singles "Långa nätter", "En famn för mig" and "Som jag hade dig förut", a duet with Lars Winnerbäck.
  Fact 3.0: Långa nätter is the debut album by singer-songwriter Melissa Horn.
  Fact 3.1: Långa nätter was released on April 30, 2008.
  Fact 3.2: Långa nätter was released on Sony Music Entertainment.
  Fact 3.3: Långa nätter was produced by Lasse Englund and Jan Radesjö.
  Fact 3.4: The album Långa nätter features the singles "Långa nätter", "En famn för mig" and "Som jag hade dig förut".
  Fact 3.5: "Som jag hade dig förut" is a duet with Lars Winnerbäck.

Retrieved items:
<item 1>
Långa nätter
Långa nätter is the debut album by singer-songwriter Melissa Horn, released April 30, 2008, on Sony Music Entertainment. It was produced by Lasse Englund and
Jan Radesjö. The album features the singles "Långa nätter", "En famn för mig" and "Som jag hade dig förut", a duet with Lars Winnerbäck.
</item 1>

<item 2>
New Haven, Connecticut
Previous influxes among ethnic groups have been African-Americans in the postwar era, and Irish, Italian and (to a lesser degree) Slavic peoples in the prewar
period.
</item 2>

<item 3>
New York City
Throughout its history, the city has been a major port of entry for immigrants into the United States; more than 12 million European immigrants were received at
Ellis Island between 1892 and 1924. The term "melting pot" was first coined to describe densely populated immigrant neighborhoods on the Lower East Side. By
1900, Germans constituted the largest immigrant group, followed by the Irish, Jews, and Italians. In 1940, whites represented 92% of the city's population.
</item 3>

<item 4>
Nothing Records
Nothing Records was an American record label specializing in industrial rock and electronic music, founded by John Malm Jr. and Trent Reznor in 1992. It is
considered an example of a vanity label, where an artist is able to run a label with some degree of independence from within a larger parent company, in this
case being Interscope Records.
</item 4>

<item 5>
Rebelle Records
Rebelle Records AB is a record label founded by Björn Afzelius in 1988. The name is a convergence of his two daughters' names "Rebecca" and "Isabelle". The
company, which holds the rights to all of Afzelius music is now located in Snekkersten, Denmark.
</item 5>

<item 6>
Multiracial Americans
Some multiracial individuals feel marginalized by U.S. society. For example, when applying to schools or for a job, or when taking standardized tests, Americans
are sometimes asked to check boxes corresponding to race or ethnicity. Typically, about five race choices are given, with the instruction to "check only one."
While some surveys offer an "other" box, this choice groups together individuals of many different multiracial types (ex: European Americans/African-Americans
are grouped with Asian/Native American Indians).
</item 6>

<item 7>
Sony Music
In 2004, SME and Bertelsmann Music Group merged as Sony BMG Music Entertainment. When Sony acquired BMG's half of the conglomerate in 2008, Sony BMG reverted to
the SME name. The buyout led to the dissolution of BMG, which then relaunched as BMG Rights Management. Out of the "Big Three" record companies, with Universal
Music Group being the largest and Warner Music Group, SME is middle-sized.
</item 7>

<item 8>
Sony Music
Sony Music Entertainment Inc. (sometimes known as Sony Music or by the initials, SME) is an American music corporation managed and operated by Sony Corporation
of America (SCA), a subsidiary of Japanese conglomerate Sony Corporation. In 1929, the enterprise was first founded as American Record Corporation (ARC) and, in
1938, was renamed Columbia Recording Corporation, following ARC's acquisition by CBS. In 1966, the company was reorganized to become CBS Records. In 1987, Sony
Corporation of Japan bought the company, and in 1991, renamed it SME. It is the world's second largest recorded music company, after Universal Music Group.
</item 8>

<item 9>
New York City
The city's population in 2010 was 44% white (33.3% non-Hispanic white), 25.5% black (23% non-Hispanic black), 0.7% Native American, and 12.7% Asian. Hispanics
of any race represented 28.6% of the population, while Asians constituted the fastest-growing segment of the city's population between 2000 and 2010; the
non-Hispanic white population declined 3 percent, the smallest recorded decline in decades; and for the first time since the Civil War, the number of blacks
declined over a decade.
</item 9>

<item 10>
Sony Music
Sony renamed the record company Sony Music Entertainment (SME) on January 1, 1991, fulfilling the terms set under the 1988 buyout, which granted only a
transitional license to the CBS trademark. The CBS Associated label was renamed Epic Associated. Also on January 1, 1991, to replace the CBS label, Sony
reintroduced the Columbia label worldwide, which it previously held in the United States and Canada only, after it acquired the international rights to the
trademark from EMI in 1990. Japan is the only country where Sony does not have rights to the Columbia name as it is controlled by Nippon Columbia, an unrelated
company. Thus, until this day, Sony Music Entertainment Japan does not use the Columbia trademark for Columbia label recordings from outside Japan which are
issued in Japan. The Columbia Records trademark's rightsholder in Spain was Bertelsmann Music Group, Germany, which Sony Music subsequently subsumed via a 2004
merger, followed by a 2008 buyout.
</item 10>
=== END ITEM id=0e7af11d18c8ab88 ===
