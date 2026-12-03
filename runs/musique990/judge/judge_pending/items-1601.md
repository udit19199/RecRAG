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

This file has 2 items.

=== ITEM id=a3b721b5075517f0 ===
Gold sentences and facts:
Sentence 0: The 2017 Major League Baseball All - Star Game was the 88th edition of the Major League Baseball All Star Game. The game was hosted by the Miami Marlins and was played at Marlins Park on July 11, 2017. It was televised nationally by Fox. The game was the first since 2002 whose outcome did not determine home - field advantage for the World Series; instead, the team with the better regular - season record will have home - field advantage. The Marlins were announced as the hosts on February 10, 2015, by Major League Baseball Commissioner Rob Manfred; the game was the Marlins' first time hosting, leaving the Tampa Bay Rays as the only MLB franchise not to have hosted an All - Star game.
  Fact 0.0: The 2017 Major League Baseball All-Star Game was the 88th edition of the Major League Baseball All-Star Game.
  Fact 0.1: The 2017 All-Star Game was hosted by the Miami Marlins.
  Fact 0.2: The 2017 All-Star Game was played at Marlins Park on July 11, 2017.
  Fact 0.3: The 2017 All-Star Game was televised nationally by Fox.
  Fact 0.4: The 2017 All-Star Game was the first since 2002 whose outcome did not determine home-field advantage for the World Series.
  Fact 0.5: Home-field advantage for the World Series instead went to the team with the better regular-season record.
  Fact 0.6: The Marlins were announced as the hosts on February 10, 2015, by Major League Baseball Commissioner Rob Manfred.
  Fact 0.7: The 2017 All-Star Game was the Marlins' first time hosting.
  Fact 0.8: After the Marlins' hosting, the Tampa Bay Rays were the only MLB franchise not to have hosted an All-Star game.
Sentence 1: MVP voting takes place before the postseason, but the results are not announced until after the World Series. The BBWAA began by polling three writers in each league city in 1938, reducing that number to two per league city in 1961. The BBWAA does not offer a clear - cut definition of what ``most valuable ''means, instead leaving the judgment to the individual voters.
  Fact 1.0: MVP voting takes place before the postseason.
  Fact 1.1: MVP results are not announced until after the World Series.
  Fact 1.2: The BBWAA began by polling three writers in each league city in 1938.
  Fact 1.3: The BBWAA reduced that number to two per league city in 1961.
  Fact 1.4: The BBWAA does not offer a clear-cut definition of what 'most valuable' means.
  Fact 1.5: The BBWAA leaves the judgment of what 'most valuable' means to the individual voters.
Sentence 2: The New York Yankees are an American professional baseball team based in the New York City borough of the Bronx. The Yankees compete in Major League Baseball (MLB) as a member club of the American League (AL) East division. They are one of two major league clubs based in New York City; the other club is the National League (NL)'s New York Mets. In the season, the club began play in the AL as the Baltimore Orioles (no relation to the modern Baltimore Orioles). Frank Farrell and Bill Devery purchased the franchise that had ceased operations and moved it to New York City, renaming the club the New York Highlanders. The Highlanders were officially renamed the Yankees in .
  Fact 2.0: The New York Yankees are an American professional baseball team based in the New York City borough of the Bronx.
  Fact 2.1: The Yankees compete in Major League Baseball (MLB) as a member club of the American League (AL) East division.
  Fact 2.2: The Yankees are one of two major league clubs based in New York City.
  Fact 2.3: The other New York City major league club is the National League's New York Mets.
  Fact 2.4: The club began play in the AL as the Baltimore Orioles, in the season.
  Fact 2.5: Frank Farrell and Bill Devery purchased the franchise that had ceased operations.
  Fact 2.6: Farrell and Devery moved the franchise to New York City.
  Fact 2.7: Farrell and Devery renamed the club the New York Highlanders.
  Fact 2.8: The Highlanders were officially renamed the Yankees.
Sentence 3: In the American League, the New York Yankees have played in 40 World Series and won 27, the Philadelphia / Kansas City / Oakland Athletics have played in 14 and won 9, and the Boston Red Sox have played in 12 and won 8, including the first World Series. In the National League, the St. Louis Cardinals have appeared in 19 and won 11, the New York / San Francisco Giants have played in 20 and won 8, the Brooklyn / Los Angeles Dodgers have appeared in 18 and won 6, and the Cincinnati Reds have appeared in 9 and won 5.
  Fact 3.0: In the American League, the New York Yankees have played in 40 World Series and won 27.
  Fact 3.1: In the American League, the Philadelphia / Kansas City / Oakland Athletics have played in 14 World Series and won 9.
  Fact 3.2: In the American League, the Boston Red Sox have played in 12 World Series and won 8, including the first World Series.
  Fact 3.3: In the National League, the St. Louis Cardinals have appeared in 19 World Series and won 11.
  Fact 3.4: In the National League, the New York / San Francisco Giants have played in 20 World Series and won 8.
  Fact 3.5: In the National League, the Brooklyn / Los Angeles Dodgers have appeared in 18 World Series and won 6.
  Fact 3.6: In the National League, the Cincinnati Reds have appeared in 9 World Series and won 5.

Retrieved items:
<item 1>
Exhibition game
It also used to be commonplace to have a team play an exhibition against Minor League affiliates during the regular season, but worries of injuries to players,
along with travel issues, have made this very rare. Exhibitions between inter-city teams in different leagues, like Chicago's Crosstown Classic and New York's
Subway Series which used to be played solely as exhibitions for bragging rights are now blended into interleague play. The annual MLB All-Star Game, played in
July between players from AL teams and players from NL teams, was long considered an exhibition match, but as of 2003 this status was questioned because the
league whose team wins the All-Star game has been awarded home field advantage for the upcoming World Series.
</item 1>

<item 2>
List of NBA All-Stars
Hall of Famer Kareem Abdul - Jabbar holds the record for most All - Star Game selections and most All - Star Games played. He was selected 19 times and played
in 18 All - Star games. Dirk Nowitzki and LeBron James both hold the record for most All - Star Game selections among active players, with 13 selections. Bob
Cousy, John Havlicek, and LeBron James are tied for the most consecutive games actually played, appearing in 13 straight All - Star Games. Tim Duncan also
played in 13 straight All - Star Games if the lockout - cancelled 1999 game is excluded. Several players were named to All - Star Game rosters, but never
actually played in the game due to injury.
</item 2>

<item 3>
NBA Most Valuable Player Award
The National Basketball Association Most Valuable Player (MVP) is an annual National Basketball Association (NBA) award given since the 1955 -- 56 season to the
best performing player of the regular season. The winner receives the Maurice Podoloff Trophy, which is named in honor of the first commissioner (then
president) of the NBA, who served from 1946 until 1963. Until the 1979 -- 80 season, the MVP was selected by a vote of NBA players. Since the 1980 -- 81 season,
the award is decided by a panel of sportswriters and broadcasters throughout the United States and Canada, each of whom casts a vote for first to fifth place
selections. Each first - place vote is worth 10 points; each second - place vote is worth seven; each third - place vote is worth five, fourth - place is worth
three and fifth - place is worth one. Starting from 2010, one ballot was cast by fans through online voting. The player with the highest point total wins the
award. As of June 2017, the current holder of the award is Russell Westbrook of the Oklahoma City Thunder.
</item 3>

<item 4>
Major League Baseball Most Valuable Player Award
MVP voting takes place before the postseason, but the results are not announced until after the World Series. The BBWAA began by polling three writers in each
league city in 1938, reducing that number to two per league city in 1961. The BBWAA does not offer a clear - cut definition of what ``most valuable ''means,
instead leaving the judgment to the individual voters.
</item 4>

<item 5>
Major League Baseball All-Star Game Most Valuable Player Award
and Ken Griffey Jr.), and another were brothers (Roberto Alomar and Sandy Alomar, Jr.). Mike Trout of the Los Angeles Angels of Anaheim became the first player
ever to win the MVP award in back - to - back years in the 86 - year history of the MLB All - Star Game when he accomplished the feat in both 2014 and 2015.
Alex Bregman of the Houston Astros is the most recent MLB All - Star Game MVP, winning the award in 2018. Only six players have won the MVP award in the only
All - Star Game in which they appeared; LaMarr Hoyt, Bo Jackson, J.D. Drew, Melky Cabrera, Eric Hosmer, and Alex Bregman.
</item 5>

<item 6>
List of Major League Baseball All-Star Games
Eighty - nine Major League Baseball All - Star Games have been played since the inaugural one in 1933. The American League (AL) leads the series with 44
victories; two games ended in ties. The National League (NL) has the longest winning streak of 11 games from 1972 -- 1982; the AL held a 13 - game unbeaten
streak from 1997 -- 2009 (including a tie in 2002). The AL previously dominated from 1933 to 1949, winning 12 of the first 16. The NL dominated from 1950 to
1987, winning 33 of 42 with 1 tie, including a stretch from 1963 to 1982 when they won 19 of 20. Since 1988 the AL has dominated, winning 24 of 31 with one tie.
In 2018 the AL took their first lead in the series since 1963.
</item 6>

<item 7>
World Series Most Valuable Player Award
Willie Mays World Series MVP Award George Springer, 2017 World Series MVP Given for Annual Most Valuable Player of the World Series Country United States
Presented by Major League Baseball History First award 1955 Most recent George Springer, 2017 Houston Astros
</item 7>

<item 8>
2016 Major League Baseball All-Star Game
The 2016 Major League Baseball All - Star Game was the 87th edition of the Major League Baseball All - Star Game. The game was hosted by the San Diego Padres
and was played at Petco Park on July 12, 2016. It was televised nationally on Fox. The American League All - Stars defeated the National League All - Stars by a
score of 4 -- 2 to win home field advantage for the 2016 World Series (which went to the Cleveland Indians). This was also the last time home - field advantage
for the World Series was determined by the outcome of the All - Star Game.
</item 8>

<item 9>
Major League Baseball All-Star Game Most Valuable Player Award
As of 2018, NL players have won the award 27 times (including one award shared by two players), and American League (AL) players have won 30 times. Baltimore
Orioles players have won the most awards for a single franchise (with six); players from the Cincinnati Reds, Los Angeles Dodgers and San Francisco Giants are
tied for the most in the NL with five each. Five players have won the award twice: Willie Mays (1963, 1968), Steve Garvey (1974, 1978), Gary Carter (1981,
1984), Cal Ripken, Jr. (1991, 2001), and Mike Trout (2014, 2015). The award has been shared by multiple players once; Bill Madlock and Jon Matlack shared the
award in 1975. Two players have won the award for a game in which their league lost: Brooks Robinson in 1966 and Carl Yastrzemski in 1970. One pair of awardees
were father and son (Ken Griffey Sr. and Ken Griffey Jr.
</item 9>

<item 10>
2017 Major League Baseball All-Star Game
The 2017 Major League Baseball All - Star Game was the 88th edition of the Major League Baseball All Star Game. The game was hosted by the Miami Marlins and was
played at Marlins Park on July 11, 2017. It was televised nationally by Fox. The game was the first since 2002 whose outcome did not determine home - field
advantage for the World Series; instead, the team with the better regular - season record will have home - field advantage. The Marlins were announced as the
hosts on February 10, 2015, by Major League Baseball Commissioner Rob Manfred; the game was the Marlins' first time hosting, leaving the Tampa Bay Rays as the
only MLB franchise not to have hosted an All - Star game.
</item 10>
=== END ITEM id=a3b721b5075517f0 ===

=== ITEM id=f6eedb2ae72232fd ===
Gold sentences and facts:
Sentence 0: The Longest Night in Shanghai () is a 2007 film produced by Japan's Movie Eye Entertainment and directed by Chinese director Zhang Yibai. It is a rare collaboration between China and Japan.
  Fact 0.0: The Longest Night in Shanghai is a 2007 film.
  Fact 0.1: The Longest Night in Shanghai was produced by Japan's Movie Eye Entertainment.
  Fact 0.2: The Longest Night in Shanghai was directed by Chinese director Zhang Yibai.
  Fact 0.3: The Longest Night in Shanghai is a rare collaboration between China and Japan.
Sentence 1: On December 8, 1941, the United States Congress declared war (Public Law 77 - 328, 55 STAT 795) on the Empire of Japan in response to that country's surprise attack on Pearl Harbor the prior day. It was formulated an hour after the Infamy Speech of US President Franklin D. Roosevelt. Japan had sent a message for the United States to its embassy in Washington earlier, but because of problems at the embassy in decoding the very long message -- the high security level assigned to the declaration meant that only personnel with very high clearances could decode it, which slowed down the process -- it was not delivered to the U.S. Secretary of State until after the Pearl Harbor attack. Following the U.S. declaration, Japan's allies, Germany and Italy, declared war on the United States, bringing the United States fully into World War II.
  Fact 1.0: The United States Congress declared war on the Empire of Japan on December 8, 1941.
  Fact 1.1: The declaration of war was Public Law 77-328, 55 Stat 795.
  Fact 1.2: The declaration of war was in response to Japan's surprise attack on Pearl Harbor the prior day.
  Fact 1.3: The declaration of war was formulated an hour after the Infamy Speech of US President Franklin D. Roosevelt.
  Fact 1.4: Japan had sent a message for the United States to its embassy in Washington earlier.
  Fact 1.5: The embassy had problems decoding the very long message.
  Fact 1.6: The declaration had a high security level, so only personnel with very high clearances could decode it, which slowed the process.
  Fact 1.7: The Japanese message was not delivered to the U.S. Secretary of State until after the Pearl Harbor attack.
  Fact 1.8: Following the U.S. declaration, Japan's allies Germany and Italy declared war on the United States.
  Fact 1.9: The declarations of war by Germany and Italy brought the United States fully into World War II.
Sentence 2: You Wenhui (; born October 20, 1979 in Shanghai) is a female Chinese beach volleyball player who competed in the 2004 Summer Olympics.
  Fact 2.0: You Wenhui was born on October 20, 1979, in Shanghai.
  Fact 2.1: You Wenhui is a female Chinese beach volleyball player.
  Fact 2.2: You Wenhui competed in the 2004 Summer Olympics.

Retrieved items:
<item 1>
The Longest Night in Shanghai
The Longest Night in Shanghai () is a 2007 film produced by Japan's Movie Eye Entertainment and directed by Chinese director Zhang Yibai. It is a rare
collaboration between China and Japan.
</item 1>

<item 2>
Article One of the United States Constitution
Congress has several powers related to war and the armed forces. Under the War Powers Clause, only Congress may declare war, but in several cases it has,
without declaring war, granted the President the authority to engage in military conflicts. Five wars have been declared in United States' history: the War of
1812, the Mexican -- American War, the Spanish -- American War, World War I and World War II. Some historians argue that the legal doctrines and legislation
passed during the operations against Pancho Villa constitute a sixth declaration of war. Congress may grant letters of marque and reprisal. Congress may
establish and support the armed forces, but no appropriation made for the support of the army may be used for more than two years. This provision was inserted
because the Framers feared the establishment of a standing army, beyond civilian control, during peacetime. Congress may regulate or call forth the state
militias, but the states retain the authority to appoint officers and train personnel. Congress also has exclusive power to make rules and regulations governing
the land and naval forces. Although the executive branch and the Pentagon have asserted an ever - increasing measure of involvement in this process, the U.S.
</item 2>

<item 3>
Korean War
On 25 June 1950, the United Nations Security Council unanimously condemned the North Korean invasion of the Republic of Korea, with UN Security Council
Resolution 82. The Soviet Union, a veto-wielding power, had boycotted the Council meetings since January 1950, protesting that the Republic of China (Taiwan),
not the People's Republic of China, held a permanent seat in the UN Security Council. After debating the matter, the Security Council, on 27 June 1950,
published Resolution 83 recommending member states provide military assistance to the Republic of Korea. On 27 June President Truman ordered U.S. air and sea
forces to help the South Korean regime. On 4 July the Soviet Deputy Foreign Minister accused the United States of starting armed intervention on behalf of South
Korea.
</item 3>

<item 4>
United States Army
The United States joined World War II in December 1941 after the Japanese attack on Pearl Harbor. On the European front, U.S. Army troops formed a significant
portion of the forces that captured North Africa and Sicily, and later fought in Italy. On D-Day, June 6, 1944, and in the subsequent liberation of Europe and
defeat of Nazi Germany, millions of U.S. Army troops played a central role. In the Pacific War, U.S. Army soldiers participated alongside the United States
Marine Corps in capturing the Pacific Islands from Japanese control. Following the Axis surrenders in May (Germany) and August (Japan) of 1945, army troops were
deployed to Japan and Germany to occupy the two defeated nations. Two years after World War II, the Army Air Forces separated from the army to become the United
States Air Force in September 1947 after decades of attempting to separate. Also, in 1948, the army was desegregated by order of President Harry S. Truman.
</item 4>

<item 5>
1939 German ultimatum to Lithuania
In January 1928, after long and difficult negotiations, Germany and Lithuania signed a border treaty, which left Klaipėda on the Lithuanian side. However,
tensions began rising in the 1930s after the Weimar Republic was replaced with Nazi Germany. An especially tense period came in February 1934 when the
Lithuanian government arrested dozens of pro-Nazi activists. In response to these arrests and trials, Germany declared a boycott of Lithuanian agricultural
imports. The boycott caused an economic crisis in Suvalkija (southern Lithuania), where farmers organized violent protests. However, after the plebiscite in
Saar most of the pro-Nazi prisoners received amnesty. In the wake of the amnesties, Lithuanian prestige suffered both abroad and in Klaipėda, allowing Germany
to strengthen its influence in the region.
</item 5>

<item 6>
Spanish–American War
President McKinley signed a joint Congressional resolution demanding Spanish withdrawal and authorizing the President to use military force to help Cuba gain
independence on April 20, 1898.. In response, Spain severed diplomatic relations with the United States on April 21. On the same day, the U.S. Navy began a
blockade of Cuba. On April 23, Spain stated that it would declare war if the US forces invaded its territory. On April 25, the U.S. Congress declared that a
state of war between the U.S. and Spain had de facto existed since April 21, the day the blockade of Cuba had begun. The United States sent an ultimatum to
Spain demanding that it surrender control of Cuba, but due to Spain not replying soon enough, the United States had assumed Spain had ignored the ultimatum and
continued to occupy Cuba.
</item 6>

<item 7>
Chihuahua (state)
The United States Congress declared war on Mexico on May 13, 1846 after only having a few hours to debate. Although President José Mariano Paredes's issuance of
a manifesto on May 23 is sometimes considered the declaration of war, Mexico officially declared war by Congress on July 7. After the American invasion of New
Mexico, Chihuahua sent 12,000 men led by Colonel Vidal to the border to stop the American military advance into the state. The Mexican forces being impatient to
confront the American forces passed beyond El Paso del Norte about 20 miles (32 km) north along the Rio Grande. The first battle that Chihuahua fought was the
battle of El Bracito; the Mexican forces consisting of 500 cavalry and 70 infantry confronted a force of 1,100–1,200 Americans on December 25, 1846. The battle
ended badly by the Mexican forces that were then forced to retreat back into the state of Chihuahua. By December 27, 1846, the American forces occupied El Paso
Del Norte. General Doniphan maintained camp in El Paso Del Norte awaiting supplies and artillery which he received in February 1847.
</item 7>

<item 8>
Pacific War
By 1937, Japan controlled Manchuria and was ready to move deeper into China. The Marco Polo Bridge Incident on 7 July 1937 provoked full-scale war between China
and Japan. The Nationalist and Communist Chinese suspended their civil war to form a nominal alliance against Japan, and the Soviet Union quickly lent support
by providing large amount of materiel to Chinese troops. In August 1937, Generalissimo Chiang Kai-shek deployed his best army to fight about 300,000 Japanese
troops in Shanghai, but, after three months of fighting, Shanghai fell. The Japanese continued to push the Chinese forces back, capturing the capital Nanking in
December 1937 and committed which was known as Nanking Massacre. In March 1938, Nationalist forces won their first victory at Taierzhuang. but then the city of
Xuzhou was taken by Japanese in May. In June 1938, Japan deployed about 350,000 troops to invade Wuhan and captured it in October. The Japanese achieved major
military victories, but world opinion—in particular in the United States—condemned Japan, especially after the Panay Incident.
</item 8>

<item 9>
United States declaration of war on Japan
On December 8, 1941, the United States Congress declared war (Public Law 77 - 328, 55 STAT 795) on the Empire of Japan in response to that country's surprise
attack on Pearl Harbor the prior day. It was formulated an hour after the Infamy Speech of US President Franklin D. Roosevelt. Japan had sent a message to the
United States to its embassy in Washington earlier, but because of problems at the embassy in decoding the very long message -- the high - security level
assigned to the declaration meant that only personnel with very high clearances could decode it, which slowed down the process -- it was not delivered to the
U.S. Secretary of State until after the Pearl Harbor attack. Following the U.S. declaration, Japan's allies, Germany and Italy, declared war on the United
States, bringing the United States fully into World War II.
</item 9>

<item 10>
BBC Television
On 1 September 1939, two days before Britain declared war on Germany, the station was taken off air with little warning; the government was concerned that the
VHF transmissions would act as a beacon to enemy aircraft homing in on London. Also, many of the television service's technical staff and engineers would be
needed for the war effort, in particular on the radar programme. The last programme transmitted was a Mickey Mouse cartoon, Mickey's Gala Premier (1933), which
was followed by test transmissions; this account refuted the popular memory according to which broadcasting was suspended before the end of the cartoon.
</item 10>

<item 11>
Qing dynasty
On 12 February 1912, after rounds of negotiations, Longyu issued an imperial edict bringing about the abdication of the child emperor Puyi. This brought an end
to over 2,000 years of Imperial China and began an extended period of instability of warlord factionalism. The unorganized political and economic systems
combined with a widespread criticism of Chinese culture led to questioning and doubt about the future. In the 1930s, the Empire of Japan invaded Northeast China
and founded Manchukuo in 1932, with Puyi, as the emperor. After the invasion by the Soviet Union, Manchukuo collapsed in 1945.
</item 11>

<item 12>
Battle of Long Island
The Battle of Long Island is also known as the Battle of Brooklyn and the Battle of Brooklyn Heights. It was fought on August 27, 1776 and was the first major
battle of the American Revolutionary War to take place after the United States declared its independence on July 4, 1776. It was a victory for the British Army
and the beginning of a successful campaign that gave them control of the strategically important city of New York. In terms of troop deployment and fighting, it
was the largest battle of the entire war.
</item 12>

<item 13>
Strategic bombing during World War II
Strategic bombing during World War II began on 1 September 1939 when Germany invaded Poland and the Luftwaffe (German Air Force) began bombing cities and the
civilian population in Poland in an indiscriminate aerial bombardment campaign. As the war continued to expand, bombing by both the Axis and the Allies
increased significantly. The RAF began bombing Germany in March 1940. In September 1940, the Luftwaffe began targeting British cities in 'The Blitz'. After the
beginning of Operation Barbarossa in June 1941, the Luftwaffe attacked Soviet cities and infrastructure. From 1942 onward, the British bombing campaign against
Germany became less restrictive and increasingly targeted industrial sites and eventually, civilian areas. When the United States began flying bombing missions
against Germany, it reinforced these efforts and controversial firebombings were carried out against Hamburg (1943), Dresden (1945), and other German cities.
</item 13>

<item 14>
The Stars and Stripes Forever
In his autobiography, Marching Along, Sousa wrote that he composed the march on Christmas Day, 1896. He was on an ocean liner on his way home from a vacation
with his wife in Europe and had just learned of the recent death of David Blakely, the manager of the Sousa Band. He composed the march in his head and
committed the notes to paper on arrival in the United States. It was first performed at Willow Grove Park, just outside Philadelphia, on May 14, 1897, and was
immediately greeted with enthusiasm. Following an Act of Congress in 1987, it was officially adopted as the national march of the United States of America.
</item 14>

<item 15>
Pacific War
In September 1940, Japan decided to cut China's only land line to the outside world by seizing Indochina, which was controlled at the time by Vichy France.
Japanese forces broke their agreement with the Vichy administration and fighting broke out, ending in a Japanese victory. On 27 September Japan signed a
military alliance with Germany and Italy, becoming one of the three Axis Powers. In practice, there was little coordination between Japan and Germany until
1944, by which time the U.S. was deciphering their secret diplomatic correspondence.
</item 15>

<item 16>
Events leading to the attack on Pearl Harbor
Beginning in 1938, the U.S. adopted a succession of increasingly restrictive trade restrictions with Japan. This included terminating its 1911 commercial treaty
with Japan in 1939, further tightened by the Export Control Act of 1940. These efforts failed to deter Japan from continuing its war in China, or from signing
the Tripartite Pact in 1940 with Nazi Germany and Fascist Italy, officially forming the Axis Powers.
</item 16>

<item 17>
Declaration of war by the United States
For the United States, Article One, Section Eight of the Constitution says ``Congress shall have power to... declare War ''. However, that passage provides no
specific format for what form legislation must have in order to be considered a`` declaration of war'' nor does the Constitution itself use this term. In the
courts, the United States Court of Appeals for the First Circuit, in Doe v. Bush, said: ``(T) he text of the October Resolution itself spells out justifications
for a war and frames itself as an 'authorization' of such a war. ''in effect saying an authorization suffices for declaration and what some may view as a formal
Congressional`` Declaration of War'' was not required by the Constitution.
</item 17>

<item 18>
Military history of the United States during World War II
Following the attack on Pearl Harbor, President Roosevelt officially pronounced 7 December 1941, as ``a date which will live in infamy ''and asked for a
declaration of war on Japan before a joint session of Congress on 8 December 1941. The motion passed with only one vote against it, in both chambers. Just three
days later, on 11 December 1941 Adolf Hitler declared war on the United States, and had already remarked on the evening of the date of the Japanese attack
that`` We ca n't lose the war at all. We now have an ally which has never been conquered in 3,000 years''.
</item 18>

<item 19>
United States declaration of war upon Germany (1941)
December 11, 1941, the United States Congress declared war upon Germany (Pub. L. 77 -- 331, Sess. 1, ch. 564, 55 Stat. 796), hours after Germany declared war on
the United States after the Japanese attack on Pearl Harbor. The vote was 88 -- 0 in the Senate and 393 -- 0 in the House.
</item 19>

<item 20>
United States Declaration of Independence
The Declaration was passed on July 2 with no opposing votes. A committee of five had drafted it to be ready when Congress voted on independence. John Adams, a
leader in pushing for independence, had persuaded the committee to select Thomas Jefferson to compose the original draft of the document, which Congress edited
to produce the final version. The Declaration was a formal explanation of why Congress had voted on July 2 to declare independence from Great Britain, more than
a year after the outbreak of the American Revolutionary War. Adams wrote to his wife Abigail, ``The Second Day of July 1776, will be the most memorable Epocha,
in the History of America ''-- although Independence Day is actually celebrated on July 4, the date that the wording of the Declaration of Independence was
approved.
</item 20>

<item 21>
Declaration of war by the United States
For the United States, Article One, Section Eight of the Constitution says ``Congress shall have power to... declare War. ''However, that passage provides no
specific format for what form legislation must have in order to be considered a`` declaration of war'' nor does the Constitution itself use this term. In the
courts, the United States Court of Appeals for the First Circuit, in Doe v. Bush, said: ``(T) he text of the October Resolution itself spells out justifications
for a war and frames itself as an 'authorization' of such a war. ''in effect saying an authorization suffices for declaration and what some may view as a formal
Congressional`` Declaration of War'' was not required by the Constitution.
</item 21>

<item 22>
Declarations of war during World War II
1941 - 06 - 22 Nazi Germany Italy Romania Soviet Union A timed - declaration of war was given by Germany at the time of the attack Invasion
</item 22>

<item 23>
Tiananmen Incident
The Tiananmen Incident took place on 5 April 1976, at Tiananmen Square in Beijing, China. The incident occurred on the traditional day of mourning, the Qingming
Festival, after the Nanjing Incident, and was triggered by the death of Premier Zhou Enlai earlier that year. Some people strongly disapproved of the removal of
the displays of mourning, and began gathering in the Square to protest against the central authorities, then largely under the auspices of the Gang of Four, who
ordered the Square to be cleared.
</item 23>

<item 24>
Gleiwitz incident
The Gleiwitz incident was a part of a larger operation carried out by Abwehr and SS forces. Other orchestrated incidents were conducted along the Polish-German
border at the same time as the Gleiwitz attack, such as a house burning in the Polish Corridor and spurious propaganda. The project was called Operation Himmler
and comprised incidents giving the appearance of Polish aggression against Germany. German newspapers and politicians, including Adolf Hitler, had made
accusations against Polish authorities for months before the 1939 invasion of organising or tolerating violent ethnic cleansing of ethnic Germans living in
Poland. On 1 September 1939, the day following the Gleiwitz attack, Germany launched Fall Weiss (Case White) the invasion of Poland, which precipitated World
War II in Europe. Hitler cited the border incidents in a speech in the Reichstag on the same day, with three of them called very serious, as justification for
his invasion of Poland. Hitler had told his generals on 22 August, "I will provide a propagandistic casus belli. Its credibility doesn't matter. The victor will
not be asked whether he told the truth".
</item 24>

<item 25>
Declaration of war by the United States
The United States has formally declared war against foreign nations five separate times, each upon prior request by the President of the United States. Four of
those five declarations came after hostilities had begun. James Madison reported that in the Federal Convention of 1787, the phrase ``make war ''was changed
to`` declare war'' in order to leave to the Executive the power to repel sudden attacks but not to commence war without the explicit approval of Congress.
Debate continues as to the legal extent of the President's authority in this regard. Public opposition to American involvement in foreign wars, particularly
during the 1930s, was expressed as support for a Constitutional Amendment that would require a national referendum on a declaration of war. Several
Constitutional Amendments, such as the Ludlow Amendment, have been proposed that would require a national referendum on a declaration of war.
</item 25>

<item 26>
One Thrilling Night
The newlywed country bumpkins from Connecticut, Mr. and Mrs. Horace Jason (John Beal and Wanda McKay), check into the Hotel Clarke in New York City, prepared to
spend their first night together as a married couple. It is also their first and last night before Horace joins the Army.
</item 26>

<item 27>
Battle of the Atlantic
The Battle of the Atlantic was the longest continuous military campaign in World War II, running from 1939 to the defeat of Nazi Germany in 1945, and was a
major part of the Naval history of World War II. At its core was the Allied naval blockade of Germany, announced the day after the declaration of war, and
Germany's subsequent counter-blockade. It was at its height from mid-1940 through to the end of 1943.
</item 27>

<item 28>
Daylight saving time
The war's end swung the pendulum back. Farmers continued to dislike DST, and many countries repealed it after the war. Britain was an exception: it retained DST
nationwide but over the years adjusted transition dates for several reasons, including special rules during the 1920s and 1930s to avoid clock shifts on Easter
mornings. The US was more typical: Congress repealed DST after 1919. President Woodrow Wilson, like Willett an avid golfer, vetoed the repeal twice but his
second veto was overridden. Only a few US cities retained DST locally thereafter, including New York so that its financial exchanges could maintain an hour of
arbitrage trading with London, and Chicago and Cleveland to keep pace with New York. Wilson's successor Warren G. Harding opposed DST as a "deception".
Reasoning that people should instead get up and go to work earlier in the summer, he ordered District of Columbia federal employees to start work at 08:00
rather than 09:00 during summer 1922. Some businesses followed suit though many others did not; the experiment was not repeated.
</item 28>

<item 29>
Pacific War
It is generally considered that the Pacific War began on 7/8 December 1941, on which date Japan invaded Thailand and attacked the British possessions of Malaya,
Singapore, and Hong Kong as well as the United States military bases in Hawaii, Wake Island, Guam and the Philippines. Some historians contend that the conflict
in Asia can be dated back to 7 July 1937 with the beginning of the Second Sino-Japanese War between the Empire of Japan and the Republic of China, or possibly
19 September 1931, beginning with the Japanese invasion of Manchuria. However, it is more widely accepted that the Pacific War itself started in early December
1941, with the Sino-Japanese War then becoming part of it as a theater of the greater World War II.[nb 9]
</item 29>

<item 30>
Pacific War
The official policy of the U.S. Government is that Thailand was not an ally of the Axis, and that the United States was not at war with Thailand. The policy of
the U.S. Government ever since 1945 has been to treat Thailand not as a former enemy, but rather as a country which had been forced into certain actions by
Japanese blackmail, before being occupied by Japanese troops. Thailand has been treated by the United States in the same way as such other Axis-occupied
countries as Belgium, Czechoslovakia, Denmark, Greece, Norway, Poland, and the Netherlands.
</item 30>

<item 31>
Nanjing
The Xinhai Revolution led to the founding of the Republic of China in January 1912 with Sun Yat-sen as the first provisional president and Nanking was selected
as its new capital. However, the Qing Empire controlled large regions to the north, so revolutionaries asked Yuan Shikai to replace Sun as president in exchange
for the abdication of Puyi, the Last Emperor. Yuan demanded the capital be Beijing (closer to his power base).
</item 31>

<item 32>
Nanjing
Zhu Yousong, however, fared a lot worse than his ancestor Zhu Yuanzhang three centuries earlier. Beset by factional conflicts, his regime could not offer
effective resistance to Qing forces, when the Qing army, led by the Manchu prince Dodo approached Jiangnan the next spring. Days after Yangzhou fell to the
Manchus in late May 1645, the Hongguang Emperor fled Nanjing, and the imperial Ming Palace was looted by local residents. On June 6, Dodo's troops approached
Nanjing, and the commander of the city's garrison, Zhao the Earl of Xincheng, promptly surrendered the city to them. The Manchus soon ordered all male residents
of the city to shave their heads in the Manchu queue way. They requisitioned a large section of the city for the bannermen's cantonment, and destroyed the
former imperial Ming Palace, but otherwise the city was spared the mass murders and destruction that befell Yangzhou.
</item 32>

<item 33>
United States declaration of war on Japan
On December 8, 1941, the United States Congress declared war (Public Law 77 - 328, 55 STAT 795) on the Empire of Japan in response to that country's surprise
attack on Pearl Harbor the prior day. It was formulated an hour after the Infamy Speech of US President Franklin D. Roosevelt. Japan had sent a message for the
United States to its embassy in Washington earlier, but because of problems at the embassy in decoding the very long message -- the high security level assigned
to the declaration meant that only personnel with very high clearances could decode it, which slowed down the process -- it was not delivered to the U.S.
Secretary of State until after the Pearl Harbor attack. Following the U.S. declaration, Japan's allies, Germany and Italy, declared war on the United States,
bringing the United States fully into World War II.
</item 33>

<item 34>
War on Terror
Support for the U.S. cooled when America made clear its determination to invade Iraq in late 2002. Even so, many of the "coalition of the willing" countries
that unconditionally supported the U.S.-led military action have sent troops to Afghanistan, particular neighboring Pakistan, which has disowned its earlier
support for the Taliban and contributed tens of thousands of soldiers to the conflict. Pakistan was also engaged in the War in North-West Pakistan (Waziristan
War). Supported by U.S. intelligence, Pakistan was attempting to remove the Taliban insurgency and al-Qaeda element from the northern tribal areas.
</item 34>

<item 35>
Pacific War
By April 1945, China had already been at war with Japan for more than seven years. Both nations were exhausted by years of battles, bombings and blockades.
After Japanese victories in Operation Ichi-Go, Japan were losing the battle in Burma and facing constant attacks from Chinese Nationalists forces and Communist
guerrillas in the country side. The Japanese army began preparations for the Battle of West Hunan in March 1945. Japanese mobilized 34th, 47th, 64th, 68th and
116th Divisions, as well as the 86th Independent Brigade, for a total of 80,000 men to seize Chinese airfields and secure railroads in West Hunan by early
April. In response, the Chinese National Military Council dispatched the 4th Front Army and the 10th and 27th Army Groups with He Yingqin as commander-in-chief.
At the same time, it airlifted the entire Chinese New 6th Corps, an American-equipped corps and veterans of the Burma Expeditionary Force, from Kunming to
Zhijiang. Chinese forces totaled 110,000 men in 20 divisions.
</item 35>

<item 36>
Siege of Boston
In November 1775, Washington sent the 25 - year - old bookseller - turned - soldier Henry Knox to bring to Boston the heavy artillery that had been captured at
Fort Ticonderoga. In a technically complex and demanding operation, Knox brought many cannons to the Boston area by January 1776. In March 1776, these artillery
fortified Dorchester Heights (which overlooked Boston and its harbor), thereby threatening the British supply lifeline. The British commander William Howe saw
the British position as indefensible and withdrew the British forces in Boston to the British stronghold at Halifax, Nova Scotia, on March 17 (celebrated today
as Evacuation Day).
</item 36>

<item 37>
Korean War
On 23 September 1946, an 8,000-strong railroad worker strike began in Pusan. Civil disorder spread throughout the country in what became known as the Autumn
uprising. On 1 October 1946, Korean police killed three students in the Daegu Uprising; protesters counter-attacked, killing 38 policemen. On 3 October, some
10,000 people attacked the Yeongcheon police station, killing three policemen and injuring some 40 more; elsewhere, some 20 landlords and pro-Japanese South
Korean officials were killed. The USAMGIK declared martial law.
</item 37>

<item 38>
United States declaration of war on Germany (1917)
On April 2, 1917, President Woodrow Wilson asked a special joint session of the United States Congress for a declaration of war against the German Empire.
Congress responded with the declaration on April 6.
</item 38>

<item 39>
Pacific War
The Manchurian Strategic Offensive Operation began on 9 August 1945, with the Soviet invasion of the Japanese puppet state of Manchukuo and was the last
campaign of the Second World War and the largest of the 1945 Soviet–Japanese War which resumed hostilities between the Soviet Union and the Empire of Japan
after almost six years of peace. Soviet gains on the continent were Manchukuo, Mengjiang (Inner Mongolia) and northern Korea. The rapid defeat of Japan's
Kwantung Army has been argued to be a significant factor in the Japanese surrender and the end of World War II, as Japan realized the Soviets were willing and
able to take the cost of invasion of its Home Islands, after their rapid conquest of Manchuria and Invasion of South Sakhalin island.
</item 39>

<item 40>
Military history of New Zealand during World War II
There was also a strong sentimental link between the former British colony and the United Kingdom, with many seeing Britain as the ``mother country ''or``
Home''. The New Zealand Prime Minister of the time Michael Joseph Savage summed this up at the outbreak of war with a broadcast on 5 September (largely written
by the Solicitor - General Henry Cornish) that became a popular cry in New Zealand during the war:
</item 40>

<item 41>
Pacific War
Chinese forces totaled 110,000 men in 20 divisions. They were supported by about 400 aircraft from Chinese and American air forces. Chinese forces achieved a
decisive victory and launched a large counterattack in this campaign. Concurrently, the Chinese managed to repel a Japanese offensive in Henan and Hubei.
Afterwards, Chinese forces retook Hunan and Hubei provinces in South China. Chinese launched a counter offensive to retake Guangxi which was the last major
Japanese stronghold in South China. In August 1945, Chinese forces successfully retook Guangxi.[citation needed]
</item 41>

<item 42>
Military history of the United States during World War II
On 11 December 1941, Adolf Hitler and Nazi Germany declared war against the United States, the same day that the United States declared war on Germany and
Italy.
</item 42>

<item 43>
Military history of the United States
World War II holds a special place in the American psyche as the country's greatest triumph, and the U.S. military personnel of World War II are frequently
referred to as "the Greatest Generation." Over 16 million served (about 11% of the population), and over 400,000 died during the war. The U.S. emerged as one of
the two undisputed superpowers along with the Soviet Union, and unlike the Soviet Union, the U.S. homeland was virtually untouched by the ravages of war. During
and following World War II, the United States and Britain developed an increasingly strong defense and intelligence relationship. Manifestations of this include
extensive basing of U.S. forces in the UK, shared intelligence, shared military technology (e.g. nuclear technology), and shared procurement.
</item 43>

<item 44>
Molotov–Ribbentrop Pact
When anti-German demonstrations erupted in Prague, Czechoslovakia, the Comintern ordered the Czech Communist Party to employ all of its strength to paralyze
"chauvinist elements." Moscow soon forced the Communist Parties of France and Great Britain to adopt an anti-war position. On 7 September, Stalin called Georgi
Dimitrov,[clarification needed] and the latter sketched a new Comintern line on the war. The new line—which stated that the war was unjust and imperialist—was
approved by the secretariat of the Communist International on 9 September. Thus, the various western Communist parties now had to oppose the war, and to vote
against war credits. Although the French Communists had unanimously voted in Parliament for war credits on 2 September and on 19 September declared their
"unshakeable will" to defend the country, on 27 September the Comintern formally instructed the party to condemn the war as imperialist. By 1 October the French
Communists advocated listening to German peace proposals, and Communist leader Maurice Thorez deserted from the French Army on 4 October and fled to Russia.
Other Communists also deserted from the army.
</item 44>

<item 45>
Twenty-First Army (Japan)
On October 12, the 18th and 104th Divisions landed, followed by command units the following day. By October 21, the provincial capital of Guangzhou was under
Japanese control. The IJA 5th Division continued to advance up the Pearl River and by November 5 had taken the city of Foshan. By the end of November, the
entire province was under Japanese control.
</item 45>

<item 46>
Declaration of war by the United States
The last time the United States declared war on any nation was in 1942, when war was declared against Axis - allied Hungary, Bulgaria, and Romania, because
President Franklin Roosevelt thought it was improper to engage in hostilities against a country without a declaration of war. Since then, every American
president has used military force without a declaration of war.
</item 46>

<item 47>
Military history of the United States during World War II
The military history of the United States in World War II covers the war against Germany, Italy, Japan and starting with the 7 December 1941 attack on Pearl
Harbor. During the first two years of World War II, the United States had maintained formal neutrality as made officially in the Quarantine Speech delivered by
U.S. President Franklin D. Roosevelt in 1937, while supplying Britain, the Soviet Union, and China with war material through the Lend - Lease Act which was
signed into law on 11 March 1941, as well as deploying the U.S. military to replace the British invasion forces in Iceland. In the Pacific Theater, there was
unofficial early U.S. combat activity such as the Flying Tigers. The U.S. economic sanctions on Japan, as part of the effort to deter Japanese military
aggression in Asia and the Pacific, was a major cause of the Japanese attack on Pearl Harbor.
</item 47>

<item 48>
Korean War
On 27 June 1950, two days after the KPA invaded and three months before the Chinese entered the war, President Truman dispatched the United States Seventh Fleet
to the Taiwan Strait, to prevent hostilities between the Nationalist Republic of China (Taiwan) and the People's Republic of China (PRC). On 4 August 1950, with
the PRC invasion of Taiwan aborted, Mao Zedong reported to the Politburo that he would intervene in Korea when the People's Liberation Army's (PLA) Taiwan
invasion force was reorganized into the PLA North East Frontier Force. China justified its entry into the war as a response to "American aggression in the guise
of the UN".
</item 48>

<item 49>
Allies of World War II
At the start of the war on 1 September 1939, the Allies consisted of France, Poland and the United Kingdom, as well as their dependent states, such as British
India. Within days they were joined by the independent Dominions of the British Commonwealth: Australia, Canada, New Zealand and South Africa. After the start
of the German invasion of North Europe until the Balkan Campaign, the Netherlands, Belgium, Greece, and Yugoslavia joined the Allies. After first having
cooperated with Germany in invading Poland whilst remaining neutral in the Allied - Axis conflict, the Soviet Union perforce joined the Allies in June 1941
after being invaded by Germany. The United States provided war materiel and money all along, and officially joined in December 1941 after the Japanese attack on
Pearl Harbor. China had already been in a prolonged war with Japan since the Marco Polo Bridge Incident of 1937, but officially joined the Allies in 1941.
</item 49>

<item 50>
Modern history
In 1912, the Republic of China was established and Sun Yat-sen was inaugurated in Nanjing as the first Provisional President. But power in Beijing already had
passed to Yuan Shikai, who had effective control of the Beiyang Army, the most powerful military force in China at the time. To prevent civil war and possible
foreign intervention from undermining the infant republic, leaders agreed to Army's demand that China be united under a Beijing government. On March 10, in
Beijing, Shikai was sworn in as the second Provisional President of the Republic of China.
</item 50>
=== END ITEM id=f6eedb2ae72232fd ===
