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

=== ITEM id=c6bb08982aa39264 ===
Gold sentences and facts:
Sentence 0: California governor Arnold Schwarzenegger signed the "Donda West Law", legislation which makes it mandatory for patients to provide medical clearance for elective cosmetic surgery.
  Fact 0.0: California governor Arnold Schwarzenegger signed the 'Donda West Law'.
  Fact 0.1: The Donda West Law is legislation that makes it mandatory for patients to provide medical clearance for elective cosmetic surgery.
Sentence 1: Several prominent Americans figure among Chretien du Bois' descendants, including former governor of Massachusetts William Floyd Weld, actor Marlon Brando, Jr., painter Mary Cassatt, journalist Maria Shriver (wife of California governor Arnold Schwarzenegger), Samuel Walton, General George Smith Patton III and film director George Lucas. W. E. B. Du Bois is also said to be a descendant.
  Fact 1.0: Several prominent Americans are descendants of Chretien du Bois.
  Fact 1.1: Former governor of Massachusetts William Floyd Weld is a descendant of Chretien du Bois.
  Fact 1.2: Actor Marlon Brando, Jr. is a descendant of Chretien du Bois.
  Fact 1.3: Painter Mary Cassatt is a descendant of Chretien du Bois.
  Fact 1.4: Journalist Maria Shriver, wife of California governor Arnold Schwarzenegger, is a descendant of Chretien du Bois.
  Fact 1.5: Samuel Walton is a descendant of Chretien du Bois.
  Fact 1.6: General George Smith Patton III is a descendant of Chretien du Bois.
  Fact 1.7: Film director George Lucas is a descendant of Chretien du Bois.
  Fact 1.8: W. E. B. Du Bois is also said to be a descendant of Chretien du Bois.

Retrieved items:
<item 1>
Maria Landi
Maria Landi (15?? – 19 January 1599), was a consort of Monaco by marriage to Ercole Grimaldi, Lord of Monaco.
</item 1>

<item 2>
David Lee (still photographer)
He is the younger brother of film director Spike Lee, and has done the still photography for all of his older brother's feature films with the exception of "Get
on the Bus" and "He Got Game". Other films he has done still photography for include "The Preacher's Wife", "The Best Man", "Pollock", "Made", "Eternal Sunshine
of the Spotless Mind", "American Gangster" and the television series "The Wire".
</item 2>

<item 3>
George Stephanopoulos
George Stephanopoulos Senior Advisor to the President In office June 7, 1993 -- December 10, 1996 President Bill Clinton Preceded by Bruce Lindsey Succeeded by
Sidney Blumenthal White House Director of Communications In office January 20, 1993 -- June 7, 1993 President Bill Clinton Preceded by Margaret Tutwiler
Succeeded by Mark Gearan Personal details George Robert Stephanopoulos (1961 - 02 - 10) February 10, 1961 (age 57) Fall River, Massachusetts, U.S. Political
party Democratic Spouse (s) Alexandra Wentworth (m. 2001) Children Education Columbia University (BA) Balliol College, Oxford (MA) Website Official website
</item 3>

<item 4>
Dwight D. Eisenhower
That evening, Eisenhower's body was placed onto a train en route to Abilene, Kansas, the last time a funeral train has been used as part of funeral proceedings
of an American president. His body arrived on April 2, and was interred later that day in a small chapel on the grounds of the Eisenhower Presidential Library.
The president's body was buried as a General of the Army. The family used an $80 standard soldier's casket, and dressed Eisenhower's body in his famous short
green jacket. His only medals worn were: the Army Distinguished Service Medal with three oak leaf clusters, the Navy Distinguished Service Medal, and the Legion
of Merit. Eisenhower is buried alongside his son Doud, who died at age 3 in 1921. His wife Mamie was buried next to him after her death in 1979.
</item 4>

<item 5>
Hillary Clinton
Raised in the Chicago suburb of Park Ridge, Clinton graduated from Wellesley College in 1969 and earned a Juris Doctor from Yale Law School in 1973. After
serving as a congressional legal counsel, she moved to Arkansas and married future president Bill Clinton in 1975; the two had met at Yale. In 1977, she
co-founded Arkansas Advocates for Children and Families. She was appointed the first female chair of the Legal Services Corporation in 1978, and became the
first female partner at Little Rock's Rose Law Firm the following year. As First Lady of Arkansas, she led a task force whose recommendations helped reform
Arkansas's public schools.
</item 5>

<item 6>
Rita Mayfield
Rita Mayfield is a member of the Illinois House of Representatives who has represented the 60th district since July 2010 after her appointment to complete the
term of State Representative Eddie Washington who died of a heart attack the month before.
</item 6>

<item 7>
Kanye West
California governor Arnold Schwarzenegger signed the "Donda West Law", legislation which makes it mandatory for patients to provide medical clearance for
elective cosmetic surgery.
</item 7>

<item 8>
Madonna (entertainer)
Life with My Sister Madonna, a book by Madonna's brother Christopher, debuted at number two on The New York Times bestseller list. The book caused some friction
between Madonna and her brother, because of the unsolicited publication. Problems also arose between Madonna and Ritchie, with the media reporting that they
were on the verge of separation. Ultimately, Madonna filed for divorce from Ritchie, citing irreconcilable differences, which was finalized in December 2008.
She decided to adopt from Malawi. The country's High Court initially approved the adoption of Chifundo "Mercy" James; however, the application was rejected
because Madonna was not a resident of the country. Madonna appealed, and on June 12, 2009, the Supreme Court of Malawi granted Madonna the right to adopt Mercy
James. She also released Celebration, her third greatest-hits album and final release with Warner. It contained the new songs "Celebration" and "Revolver" along
with 34 hits spanning her career. Celebration reached number one in the UK, tying her with Elvis Presley as the solo act with most number one albums in the
British chart history.
</item 8>

<item 9>
Marriage Protection Act
The Marriage Protection Act (MPA) was a bill introduced in the United States Congress in 2003 to amend the federal judicial code to deny federal courts
jurisdiction to hear or decide any question pertaining to the interpretation of the Defense of Marriage Act (DOMA) or the MPA itself. Introduced as during the
108th Congress, the Republican-controlled House passed it in 2004, but it did not pass the Senate.
</item 9>

<item 10>
Kanye West
On January 5, 2012, West announced his establishment of the creative content company DONDA, named after his late mother Donda West. In his announcement, West
proclaimed that the company would "pick up where Steve Jobs left off"; DONDA would operate as "a design company which will galvanize amazing thinkers in a
creative space to bounce their dreams and ideas" with the "goal to make products and experiences that people want and can afford." West is notoriously secretive
about the company's operations, maintaining neither an official website nor a social media presence. In stating DONDA's creative philosophy, West articulated
the need to "put creatives in a room together with like minds" in order to "simplify and aesthetically improve everything we see, taste, touch, and feel.".
Contemporary critics have noted the consistent minimalistic aesthetic exhibited throughout DONDA creative projects.
</item 10>

<item 11>
Kourtney Kardashian
Kourtney Mary Kardashian was born in Los Angeles, California on April 18, 1979 to Robert and Kris. She has two younger sisters, Kim and Khloé, and a younger
brother, Robert (Rob). In 1991, her parents got divorced and her mother married Bruce Jenner, a 1976 Summer Olympics decathlon winner (Jenner later changed her
name to Caitlyn) in 1991. Through their marriage, Kardashian gained stepbrothers Burton ``Burt '', Brandon, and Brody; stepsister Casey; and half - sisters
Kendall and Kylie.
</item 11>

<item 12>
Dweezil Zappa
Dweezil Zappa was born in Los Angeles, California to Frank Zappa and Gail Zappa. He is the second of four siblings: his older sister, Moon, younger sister Diva
and younger brother Ahmet, and is the cousin of actress Lala Sloatman. Zappa's father was of Sicilian, Greek, Arab, and French descent, and his mother was of
French, Irish and mostly Danish ancestry.
</item 12>

<item 13>
Jason Deere
Jason Todd Deere (born December 19, 1968 in Enid, Oklahoma) is an American singer, songwriter and record producer. He has written memorable songs for acts like
Lady Antebellum, Little Big Town, LeAnn Rimes, Jessica Simpson, Jim Brickman, SHeDAISY, Be Be Winans, Natalie Grant, Point of Grace, Wanessa Camargo, Leonardo,
Luiza Possi, The Wreckers and he has a lengthy list of film, television and production credits.
</item 13>

<item 14>
Beyoncé
Following the disbandment of Destiny's Child in June 2005, she released her second solo album, B'Day (2006), which contained hits "Déjà Vu", "Irreplaceable",
and "Beautiful Liar". Beyoncé also ventured into acting, with a Golden Globe-nominated performance in Dreamgirls (2006), and starring roles in The Pink Panther
(2006) and Obsessed (2009). Her marriage to rapper Jay Z and portrayal of Etta James in Cadillac Records (2008) influenced her third album, I Am... Sasha Fierce
(2008), which saw the birth of her alter-ego Sasha Fierce and earned a record-setting six Grammy Awards in 2010, including Song of the Year for "Single Ladies
(Put a Ring on It)". Beyoncé took a hiatus from music in 2010 and took over management of her career; her fourth album 4 (2011) was subsequently mellower in
tone, exploring 1970s funk, 1980s pop, and 1990s soul. Her critically acclaimed fifth studio album, Beyoncé (2013), was distinguished from previous releases by
its experimental production and exploration of darker themes.
</item 14>

<item 15>
William B. Broydrick
William B. Broydrick (born October 30, 1948 in Boston, Massachusetts), was a member of the Wisconsin State Assembly, serving in the 16th Assembly District. He
graduated from Cornell University with a B.A. in Government in 1970 and attended Johns Hopkins University 1970-1971. Broydrick is married with one child.
</item 15>

<item 16>
Dhasanawalaya Sornsongkram
Than Phu Ying Dhasanawalaya Sornsongkram (; ; ), née Dhasanawalaya Ratanakul Serireongrit (; ; born 11 November 1945 in Switzerland), is the only daughter of
Galyani Vadhana, Princess of Naradhiwas and niece of King Bhumibol Adulyadej.
</item 16>

<item 17>
Chrétien DuBois
Several prominent Americans figure among Chretien du Bois' descendants, including former governor of Massachusetts William Floyd Weld, actor Marlon Brando, Jr.,
painter Mary Cassatt, journalist Maria Shriver (wife of California governor Arnold Schwarzenegger), Samuel Walton, General George Smith Patton III and film
director George Lucas. W. E. B. Du Bois is also said to be a descendant.
</item 17>

<item 18>
Coles Bashford
Coles Bashford (January 24, 1816 – April 25, 1878) was an American lawyer and politician who became the fifth Governor of Wisconsin, and one of the founders of
the U.S. Republican Party. His one term as governor ended in a bribery scandal that ended in him fleeing Wisconsin, but he was later instrumental in the
government of the newly formed Arizona Territory.
</item 18>

<item 19>
Ellen Hamlin
Ellen Vesta Emery Hamlin (September 14, 1835 – February 1, 1925) was the second wife of Vice President Hannibal Hamlin who served in the first term of the
administration of President Abraham Lincoln. They were married a year after the death of his first wife Sarah Jane Emery in 1855 who was also her half-sister.
She had two children with Hannibal Hamlin: Hannibal Emery, who later became the attorney general of Maine, and Frank. Hamlin also had four children from his
first marriage: George Hamlin, Charles Hamlin, Cyrus Hamlin, and Sarah Hamlin Batchelder.
</item 19>

<item 20>
List of show business families
Actress / director / singer Phylicia Rashād is the older sister of performer Debbie Allen, who is married to former NBA basketball player, Norm Nixon. Phylicia
Rashād is the former spouse of both Victor Willis, former lead singer of the group Village People, and former NFL football player turned sportscaster, Ahmad
Rashād. Phylicia and Ahmad Rashād are the parents of actress Condola Rashād.
</item 20>

<item 21>
Mother-in-Law Lounge
The Mother-in-Law Lounge is a live music venue, pub and a shrine in New Orleans, Louisiana dedicated to the memory of rhythm and blues singer, Ernie K-Doe. It
is at the downtown river corner of Claiborne Avenue and Columbus Street in the 7th Ward of New Orleans. The exterior of the building is decorated with colorful
murals depicting K-Doe and other prominent figures in New Orleans music, especially people who collaborated with K-Doe.
</item 21>

<item 22>
Olivia Mariamne Devenish
Olivia Mariamne Devenish (16 February 1771 – 26 November 1814), was the spouse of Thomas Stamford Raffles, vice governor of Java (1811–1816), from 1805 to 1814.
A memorial monument was erected to her memory in the botanical garden of Buitenzorg (Bogor).
</item 22>

<item 23>
Daniel Dunklin
Daniel Dunklin (January 14, 1790 – August 25, 1844) was the fifth Governor of Missouri, serving from 1832 to 1836. He also served as the state's third
Lieutenant Governor. Dunklin is considered the "Father of Public Schools" in Missouri. Dunklin was also the father-in-law of Missouri Lieutenant Governor
Franklin Cannon. Dunklin County, in the Missouri bootheel, is named so in his honor.
</item 23>

<item 24>
Taylor Armstrong
Taylor Armstrong Armstrong at the 2012 GQ Men of the Year Awards Shana Lynette Hughes (1971 - 06 - 10) June 10, 1971 (age 46) Independence, Kansas, United
States Residence Beverly Hills, California, United States Other names Shana Taylor, Shana Ford, Taylor Ford Occupation Television personality, philanthropist
Years active 2010 -- present Known for The Real Housewives of Beverly Hills Spouse (s) Russell Armstrong (2005 -- 2011; his death) John Bluher (2014 -- present)
Children
</item 24>

<item 25>
List of The West Wing characters
Andrea 'Andy' Wyatt is a fictional character in the television serial drama The West Wing, played by Kathleen York. She is a recurring character throughout the
first five seasons and final seventh season. A Democratic member of the United States House of Representatives for the state of Maryland, she is a strong ally
of the Bartlett White House and former wife of communications director, Toby Ziegler.
</item 25>

<item 26>
Gary Wilhelms
Gary Lee Wilhelms (born January 17, 1938), was an American politician who was a member of the Oregon House of Representatives. He was House Republican Leader in
1979.
</item 26>

<item 27>
Pam Faris
Pam Faris is a former Democratic member of the Michigan House of Representatives and a former employee with the Genessee Circuit Court system. She is the wife
of former Lieutenant Governor John D. Cherry.
</item 27>

<item 28>
Friday Osanebi
Friday Ossai Osanebi (born August 7, 1980) is a Nigerian and a member of the Delta State House of Assembly the Lawmaker representing Ndokwa East Local
Government Constituency in the State House of Assembly.
</item 28>

<item 29>
Hank Moonjean
Hank Moonjean died from pancreatic cancer at his Hollywood Hills residence on October 7, 2012, at the age of 82. He was survived by his partner of 53 years,
Bradley Bennett.
</item 29>

<item 30>
Beyoncé
At the 57th Annual Grammy Awards in February 2015, Beyoncé was nominated for six awards, ultimately winning three: Best R&B Performance and Best R&B Song for
"Drunk in Love", and Best Surround Sound Album for Beyoncé. She was nominated for Album of the Year but the award was won by Beck for his Morning Phase album.
In August, the cover of the September issue of Vogue magazine was unveiled online, Beyoncé as the cover star, becoming the first African-American artist and
third African-American woman in general to cover the September issue. She headlined the 2015 Made in America festival in early September and also the Global
Citizen Festival later that month. Beyoncé made an uncredited featured appearance on the track "Hymn for the Weekend" by British rock band Coldplay, on their
seventh studio album A Head Full of Dreams (2015), which saw release in December. On January 7, 2016, Pepsi announced Beyoncé would perform alongside Coldplay
at Super Bowl 50 in February. Knowles has previously performed at four Super Bowl shows throughout her career, serving as the main headliner of the 47th Super
Bowl halftime show in 2013.
</item 30>

<item 31>
Margaret Doherty
Margaret Doherty (born c. 1951) is an American politician and a Democratic member of the Oregon House of Representatives representing District 35 since her
September 21, 2009 appointment by Multnomah and Washington County Commissioners to fill the vacancy caused by the resignation of Larry Galizio.
</item 31>

<item 32>
Ella Grasso
Ella Tambussi Grasso (May 10, 1919 – February 5, 1981) was an American politician and member of the Democratic Party who served as the 83rd Governor of
Connecticut from January 8, 1975, to December 31, 1980. She was the first woman elected to this office and the first woman to be elected governor of a U.S.
state without having been the spouse or widow of a former governor. She resigned as Governor due to her battle with ovarian cancer.
</item 32>

<item 33>
Raeanne Presley
Raeanne Presley is an American politician of the Republican Party, having served four terms as Mayor of Branson, Missouri. Presley had previously served as an
alderman in Branson, and had lost an election for mayor to Lou Schaeffer in the mid-1990s. She was defeated for re-election in 2015 by the current mayor, Karen
Best.
</item 33>

<item 34>
Joan Shorenstein
In 1985 Joan Shorenstein died of breast cancer and the following year, her parents donated $5 million to Harvard University to establish what is now known as
the Shorenstein Center on Media, Politics and Public Policy. It is currently run by the former Senior Vice President and Deputy Publisher of the "Los Angeles
Times," Nicco Mele.
</item 34>

<item 35>
Consort Dowager Zhao
Very little is known about the future Consort Dowager Zhao's background. It is known that she was considered very beautiful and was favored by Liu Yan. In 920,
she gave birth to his third son Liu Hongdu — who would effectively become his oldest son since Liu Hongdu's older brothers Liu Yaoshu (劉耀樞) and Liu Guitu (劉龜圖)
would both die early. During Liu Yan's "Dayou" era (928-942), she would receive the imperial consort title "Zhaoyi" (昭儀).
</item 35>

<item 36>
Ko Yong-hui
Ko Yong-hui (; 26 June 1952 – 13 August 2004), also spelled Ko Young-hee, was the North Korean supreme leader Kim Jong-il's consort and the mother of North
Korea's current leader, Kim Jong-un. Within North Korea she is only referred to by titles, such as "The Respected Mother who is the Most Faithful and Loyal
'Subject' to the Dear Leader Comrade Supreme Commander", "The Mother of Pyongyang", and "The Mother of Great Songun Korea."
</item 36>

<item 37>
Linda Greenhouse
Linda Joyce Greenhouse (born January 9, 1947) is the Knight Distinguished Journalist in Residence and Joseph M. Goldstein Lecturer in Law at Yale Law School.
She is a Pulitzer Prize-winning reporter who covered the United States Supreme Court for nearly three decades for "The New York Times". She is President of the
American Philosophical Society (since 2017), and a member of the Phi Beta Kappa Senate.
</item 37>

<item 38>
Michael P. McAuliffe
Michael P. McAuliffe (born December 7, 1963) is a former Republican member of the Illinois House of Representatives, representing the 20th district in
northwestern Chicago. He was first appointed in 1997, following the death of his father, Roger McAuliffe; between them, the McAuliffes represented northwestern
Chicago for 46 years. On June 17, 2019, McAuliffe resigned from the Illinois House of Representatives. He was the only Republican to represent a significant
portion of Chicago in the Illinois General Assembly. On June 29, 2019, Republican Bradley Stephens, the Mayor of Rosemont, was appointed to succeed McAuliffe.
</item 38>

<item 39>
Dean Sanpei
Dean Sanpei is an American politician and a Republican member of the Utah House of Representatives representing District 63 since his June 10, 2010 appointment
to fill the vacancy caused by the resignation of Stephen Clark. He lives in Provo with his wife, Hinckley, and their two children: Joelle and Timothy.
</item 39>

<item 40>
Dagmar Dolby
Dagmar Dolby is the widow of the surround sound pioneer Ray Dolby, who died in 2013. According to "Forbes", she has a net worth of $4.1 billion in January 2018.
</item 40>

<item 41>
Wayne Waddell
Leo Wayne Waddell (born October 14, 1948) is a Shreveport businessman and a Republican former member of the Louisiana House of Representatives from District 5
in Caddo Parish. He ran unopposed in the 2007 nonpartisan blanket primary but resigned before he completed his third term in the body.
</item 41>

<item 42>
Lil Durk
Due to the popularity of ``L's Anthem ''and its follow - up single,`` Dis Ai n't What U Want'' in 2013, Durk accepted a joint venture deal with his collective
Only the Family and Def Jam Recordings.
</item 42>

<item 43>
Jeffrey Peterson
In 2005, Peterson was appointed to the cross-border transactions committee of the Arizona Department of Real Estate. The committee is focused on international
real estate transactions between residents of Arizona and Mexico. In the same year, he was appointed as the chairman of the Technology Subcommittee of the 2006
Executive Bond Committee, by Phoenix Mayor Phil Gordon. The $850 million bond initiative was approved by voters in March 2006. He also financially supported the
March 25, 2006, and April 10, 2006, reform marches organized by immigrants and he was a co-host at a June 1, 2006, fundraiser for Arizona Senatorial candidate
Jim Pederson, featuring former president, Bill Clinton. Jeffrey held a fundraiser at his residence for Barack Obama featuring Democratic National Committee
Chairman Howard Dean and actress Scarlett Johansson on August 21, 2008. Peterson was named as a co-host at an October 19, 2016 fundraising event for Democratic
candidate Hillary Clinton featuring Chelsea Clinton at a private residence in Phoenix.In 2013, Peterson was appointed to the Board of Directors of the U.S.
Philippines Society, a Washington, D.C.
</item 43>

<item 44>
Say Hello 2 Heaven
Cornell wrote ``Say Hello 2 Heaven ''as a tribute to his roommate, Mother Love Bone vocalist Andrew Wood, who at the time had recently died of a heroin
overdose.
</item 44>

<item 45>
John Breathitt
John Breathitt (September 9, 1786 – February 21, 1834) was the 11th Governor of Kentucky. He was the first Democrat to hold this office and was the second
Kentucky governor to die in office. Shortly after his death, Breathitt County, Kentucky was created and named in his honor.
</item 45>

<item 46>
Mary Ann Love
Mary Ann Love (born February 21, 1940) is an American politician from Maryland and a member of the Democratic Party. She served 4 full terms in the Maryland
House of Delegates, representing Maryland's District 32. Love was originally appointed to the seat in 1993, but has since been elected in her own right. She
most recently served on the Economic Matters Committee. Love declined to run for reelection in 2014.
</item 46>

<item 47>
Capital punishment in Illinois
Democratic Governor Pat Quinn signed legislation on March 9, 2011 to abolish the death penalty in Illinois to go into effect July 1, 2011, and commuted the
death sentences of the fifteen inmates on Illinois' death row to life imprisonment. Quinn was criticized for signing the bill after saying that he supported the
death penalty during the 2010 gubernatorial campaign after which he defeated the Republican candidate with 50.4% of the vote.
</item 47>

<item 48>
Daniel Poling
Daniel Joseph Poling (born October 3, 1954 in Parkersburg, West Virginia) is an American politician and a Democratic member of the West Virginia House of
Delegates representing District 10 since his January 2007 appointment by West Virginia Governor Joe Manchin to fill the vacancy caused by the resignation of
Representative J. D. Beane.
</item 48>

<item 49>
Kanye West
The funeral and burial for Donda West was held in Oklahoma City on November 20, 2007. West played his first concert following the funeral at The O2 in London on
November 22. He dedicated a performance of "Hey Mama", as well as a cover of Journey's "Don't Stop Believin'", to his mother, and did so on all other dates of
his Glow in the Dark tour.
</item 49>

<item 50>
Vestal Goodman
Vestal Goodman died at the age 74 of complications from influenza while on Christmas vacation in Florida with her family. She died in the ambulance on the way
to the hospital in Celebration, Florida. Her son Rick said it was very appropriate for her death that it would happen in a place called Celebration.
</item 50>
=== END ITEM id=c6bb08982aa39264 ===

=== ITEM id=93e957b8a2192315 ===
Gold sentences and facts:
Sentence 0: With NBA scoring champion Kevin Durant, second-year point guard Russell Westbrook, and forward Jeff Green leading the way, the Thunder made the playoffs as the youngest team in the NBA with the 28th highest total salary in the league. The team became the youngest NBA playoff team (23.19, using data going back to 1952) based on average age weighted by minutes played. The Thunder were then eliminated by the eventual NBA champions, the Los Angeles Lakers in six games in the First Round. The 2009-10 Oklahoma City Thunder and the 2007-08 Denver Nuggets are tied at 50-32 for having the best 8th seed record in NBA history.
  Fact 0.0: With NBA scoring champion Kevin Durant, second-year point guard Russell Westbrook, and forward Jeff Green leading the way, the Thunder made the playoffs.
  Fact 0.1: The Thunder made the playoffs as the youngest team in the NBA.
  Fact 0.2: The Thunder made the playoffs with the 28th highest total salary in the league.
  Fact 0.3: The Thunder became the youngest NBA playoff team (23.19, using data going back to 1952) based on average age weighted by minutes played.
  Fact 0.4: The Thunder were eliminated by the eventual NBA champions, the Los Angeles Lakers, in six games in the First Round.
  Fact 0.5: The 2009-10 Oklahoma City Thunder and the 2007-08 Denver Nuggets are tied at 50-32 for having the best 8th seed record in NBA history.
Sentence 1: Wilt Chamberlain holds the all - time records for total points scored (4,029) and points per game (50.4) in a season; both records were achieved in the 1961 -- 62 season. He also holds the rookie records for points per game when he averaged 37.6 points in the 1959 -- 60 season. Among active players, Kevin Durant has the highest point total (2,593) and the highest scoring average (32.0) in a season; both were achieved in the 2013 -- 14 season.
  Fact 1.0: Wilt Chamberlain holds the all-time record for total points scored in a season (4,029).
  Fact 1.1: Wilt Chamberlain holds the all-time record for points per game in a season (50.4).
  Fact 1.2: Both of Wilt Chamberlain's all-time season records were achieved in the 1961-62 season.
  Fact 1.3: Wilt Chamberlain holds the rookie record for points per game, averaging 37.6 points in the 1959-60 season.
  Fact 1.4: Among active players, Kevin Durant has the highest point total in a season (2,593).
  Fact 1.5: Among active players, Kevin Durant has the highest scoring average in a season (32.0).
  Fact 1.6: Both of Kevin Durant's season records were achieved in the 2013-14 season.

Retrieved items:
<item 1>
List of National Basketball Association annual scoring leaders
Wilt Chamberlain holds the all - time records for total points scored (4,029) and points per game (50.4) in a season; both records were achieved in the 1961 --
62 season. He also holds the rookie records for points per game when he averaged 37.6 points in the 1959 -- 60 season. Among active players, Kevin Durant has
the highest point total (2,593) and the highest scoring average (32.0) in a season; both were achieved in the 2013 -- 14 season.
</item 1>

<item 2>
List of highest-scoring NBA games
The highest - scoring regular season game is the triple - overtime game between the Detroit Pistons and the Denver Nuggets on December 13, 1983. The two teams
combined to score 370 points, with the Pistons defeating the Nuggets 186 -- 184. An NBA - record four players scored over 40 points in the game, including the
Nuggets' Kiki Vandeweghe with a game - high 51. The two teams also set several other NBA records, including the most points scored by one team (186 points), the
most points scored by a losing team (184), the most field goals by two teams (142), most field goals by one team (74) and most assists by two teams (93).
</item 2>

<item 3>
List of NBA All-Stars
Hall of Famer Kareem Abdul - Jabbar holds the record for most All - Star Game selections and most All - Star Games played. He was selected 19 times and played
in 18 All - Star games. LeBron James holds the record for most All - Star Game selections among active players, with 14 selections. LeBron James also holds the
record for most consecutive games played, with 14. Bob Cousy and John Havlicek are tied for second most consecutive games actually played, appearing in 13
straight All - Star Games. Tim Duncan also played in 13 straight All - Star Games if the lockout - cancelled 1999 game is excluded. Several players were named
to All - Star Game rosters, but never actually played in the game due to injury.
</item 3>

<item 4>
Kobe Bryant
With career averages of 25.0 points, 5.2 rebounds, 4.7 assists, and 1.4 steals per game, he is considered one of the most complete players in NBA history. He
was the first player in NBA history to have at least 30,000 career points and 6,000 career assists, and is one of only four players with 25,000 points, 6,000
rebounds and 6,000 assists. Bryant led the NBA in scoring during the 2005 -- 06 and 2006 -- 07 seasons. His 81 - point performance against Toronto in 2006 was
the second - highest in NBA history, behind only Chamberlain's 100. He has scored at least 50 points 24 times in his career, which is third in league history
behind Jordan (31) and Chamberlain (118); six times Bryant scored at least 60. He was just the third player in NBA history to average 40 points in a calendar
month, which he has accomplished four times.
</item 4>

<item 5>
List of National Basketball Association annual scoring leaders
At 21 years and 197 days, Durant is the youngest scoring leader in NBA history, averaging 30.1 points in the 2009 -- 10 season. Russell Westbrook led the league
with an average of 31.6 points in the 2016 -- 17 season, when he also became the second NBA player to average a triple - double in a season. The most recent
champion is James Harden.
</item 5>

<item 6>
NBA Most Valuable Player Award
The National Basketball Association Most Valuable Player (MVP) is an annual National Basketball Association (NBA) award given since the 1955 -- 56 season to the
best performing player of the regular season. The winner receives the Maurice Podoloff Trophy, which is named in honor of the first commissioner (then
president) of the NBA, who served from 1946 until 1963. Until the 1979 -- 80 season, the MVP was selected by a vote of NBA players. Since the 1980 -- 81 season,
the award is decided by a panel of sportswriters and broadcasters throughout the United States and Canada, each of whom casts a vote for first to fifth place
selections. Each first - place vote is worth 10 points; each second - place vote is worth seven; each third - place vote is worth five, fourth - place is worth
three and fifth - place is worth one. Starting from 2010, one ballot was cast by fans through online voting. The player with the highest point total wins the
award. As of June 2017, the current holder of the award is Russell Westbrook of the Oklahoma City Thunder.
</item 6>

<item 7>
Premier League records and statistics
Most points in a season: 95, Chelsea (2004 -- 05) Fewest points in a season: 11, Derby County (2007 -- 08) Most points in a season without winning the league:
89, Manchester United (2011 -- 12) Fewest points in a season while winning the league: 75, Manchester United (1996 -- 97) Most points in a season while being
relegated: 42 games: 49, Crystal Palace (1992 -- 93) 38 games: 42, West Ham United (2002 -- 03) Fewest points in a season while surviving relegation: 34, West
Bromwich Albion (2004 -- 05)
</item 7>

<item 8>
List of NBA All-Stars
Hall of Famer Kareem Abdul - Jabbar holds the record for most All - Star Game selections and most All - Star Games played. He was selected 19 times and played
in 18 All - Star games. Dirk Nowitzki and LeBron James both hold the record for most All - Star Game selections among active players, with 13 selections. Bob
Cousy, John Havlicek, and LeBron James are tied for the most consecutive games actually played, appearing in 13 straight All - Star Games. Tim Duncan also
played in 13 straight All - Star Games if the lockout - cancelled 1999 game is excluded. Several players were named to All - Star Game rosters, but never
actually played in the game due to injury.
</item 8>

<item 9>
Kobe Bryant
Kobe Bean Bryant (born August 23, 1978) is an American retired professional basketball player and businessman. He played his entire 20 - year career with the
Los Angeles Lakers of the National Basketball Association (NBA). He entered the NBA directly from high school and won five NBA championships with the Lakers.
Bryant is an 18 - time All - Star, 15 - time member of the All - NBA Team, and 12 - time member of the All - Defensive team. He led the NBA in scoring during
two seasons, and ranks third on the league's all - time regular season scoring and fourth on the all - time postseason scoring list. He holds the NBA record for
the most seasons playing with one franchise for an entire career, and is widely regarded as one of the greatest basketball players of all time. Bryant is the
first guard in NBA history to play for at least 20 seasons.
</item 9>

<item 10>
List of National Basketball Association longest winning streaks
This is a list of the longest winning streaks in National Basketball Association (NBA) history. The list includes streaks that started at the end of one season
and carried over into the following season. There are two lists, streaks that consist entirely of regular - season games and streaks made up of playoff games
only. The Los Angeles Lakers hold the record for the longest winning streak in NBA history. They won 33 straight games in the 1971 -- 72 season, compiling a
season - best 69 -- 13 record and went on to win the NBA Finals. In the 2016 -- 17 season, the Golden State Warriors posted a season - best 67 -- 15 regular -
season record and began the 2017 playoffs with a 15 game win - streak, the most consecutive wins in NBA playoff history. They went on to win the NBA
Championship with a 16 -- 1 (. 941 winning percentage) record, the best playoff record in NBA history.
</item 10>
=== END ITEM id=93e957b8a2192315 ===

=== ITEM id=5a8e4750d9f5a1da ===
Gold sentences and facts:
Sentence 0: James Cottriall (born 1 January 1986, Stratford upon Avon) is an English musician, currently living in Los Angeles, California. He became famous throughout Austria with the success of his first single, "Unbreakable", which spent twenty weeks in the Austrian top 40 charts in summer 2010. "Unbreakable" was nominated for the Song of the Year category at the 2010 Austrian music Amadeus Awards.
  Fact 0.0: James Cottriall was born on 1 January 1986 in Stratford upon Avon.
  Fact 0.1: James Cottriall is an English musician.
  Fact 0.2: James Cottriall currently lives in Los Angeles, California.
  Fact 0.3: James Cottriall became famous throughout Austria with the success of his first single, "Unbreakable".
  Fact 0.4: "Unbreakable" spent twenty weeks in the Austrian top 40 charts in summer 2010.
  Fact 0.5: "Unbreakable" was nominated for the Song of the Year category at the 2010 Austrian music Amadeus Awards.
Sentence 1: "Smile" is a song by English musician James Cottriall, from his second studio album "Love Is Louder". It was released in Austria as a digital download on 11 November 2011. It entered the Austrian Singles Chart at number 48, and has peaked to number 12.
  Fact 1.0: "Smile" is a song by English musician James Cottriall.
  Fact 1.1: "Smile" is from James Cottriall's second studio album "Love Is Louder".
  Fact 1.2: "Smile" was released in Austria as a digital download on 11 November 2011.
  Fact 1.3: "Smile" entered the Austrian Singles Chart at number 48.
  Fact 1.4: "Smile" has peaked to number 12.

Retrieved items:
<item 1>
Clara Morris
Clara Morris (March 17, 1849 – November 20, 1925) (her birth date is sometimes given as 1846/48) was an American actress.
</item 1>

<item 2>
Happy Birthday to You
None of the early appearances of the ``Happy Birthday to You ''lyrics included credits or copyright notices. The Summy Company registered a copyright in 1935,
crediting authors Preston Ware Orem and Mrs. R. R. Forman. In 1988, Warner / Chappell Music purchased the company owning the copyright for US $25 million, with
the value of`` Happy Birthday'' estimated at US $5 million. Based on the 1935 copyright registration, Warner claimed that the United States copyright will not
expire until 2030, and that unauthorized public performances of the song are illegal unless royalties are paid to Warner. In one specific instance in February
2010, these royalties were said to amount to US $700. By one estimate, the song is the highest - earning single song in history, with estimated earnings since
its creation of US $50 million. In the European Union, the copyright for the song expired on January 1, 2017.
</item 2>

<item 3>
Yo Yo Honey Singh
Hirdesh Singh (born 15 March 1983), better known by his stage name Yo Yo Honey Singh or Honey Singh, is an Indian music producer, Indi - pop singer and film
actor. He started as a session and recording artist, and became a Bhangra music producer. He has also begun to produce music for Bollywood films.
</item 3>

<item 4>
Please Smile Again
"Please Smile Again" is Namie Amuro's 17th solo single on the Avex Trax label. Although the single "Think of Me / No More Tears" (2001) was slated to be
released in December, it was pushed back until the next year making "Please Smile Again" the last single to precede her 4th studio album, "Break the Rules"
(2000). It was certified gold for 200,000 copies shipped to stores.
</item 4>

<item 5>
Smile (James Cottriall song)
"Smile" is a song by English musician James Cottriall, from his second studio album "Love Is Louder". It was released in Austria as a digital download on 11
November 2011. It entered the Austrian Singles Chart at number 48, and has peaked to number 12.
</item 5>

<item 6>
Del LaGrace Volcano
Del LaGrace Volcano (born July 26th, 1957) is a genderqueer artist, performer, and activist from California. A formally trained photographer, Del's work
includes installation, performance and film and interrogates the performance of gender on several levels, especially the performance of masculinity and
femininity.
</item 6>

<item 7>
Just to See You Smile
``Just to See You Smile ''is a song written by Mark Nesler and Tony Martin, and performed by American country music artist Tim McGraw. It was released in August
1997 as the third single from McGraw's fourth studio album Everywhere. Having spent 42 weeks on the Billboard chart, it set what was then a record for being the
longest - running single on the Billboard country chart since the inception of Nielsen SoundScan in 1990. It was also the longest chart run for any country
single in the 1990s.
</item 7>

<item 8>
Lists of oldest cricketers
Name Country Date of birth Debut Age as at 27 August 2017 Rangana Herath Sri Lanka 19 March 1978 22 September 1999 7004144060000000000 ♠ 39 years, 161 days
Zulfiqar Babar Pakistan 10 December 1978 14 October 2013 7004141400000000000 ♠ 38 years, 260 days Mohammad Hafeez Pakistan 17 October 1980 20 August 2003
7004134630000000000 ♠ 36 years, 314 days
</item 8>

<item 9>
The House of Smiles
The House of Smiles () is a 1991 Italian film directed by Marco Ferreri. It depicts a romance between an old man and an old woman inside a care home.
</item 9>

<item 10>
The Two Sides of the Smothers Brothers
The Two Sides of the Smothers Brothers (released September 1, 1962 on Mercury Records) is the second comedy album by the Smothers Brothers. Side A (tracks 1-6)
consisted of comedy and was recorded at The Crystal Palace in St. Louis during a live performance. Side B (tracks 7-12) was recorded at the Bell Sound Studio in
New York City with a full orchestra and represented the singing side of the boys. It reached number 26 on the "Billboard" Pop Albums chart.
</item 10>
=== END ITEM id=5a8e4750d9f5a1da ===

=== ITEM id=d538a372b9a31c38 ===
Gold sentences and facts:
Sentence 0: Rio Linda High School is a high school located in Rio Linda, Sacramento, CA. It has an enrollment of 2,035 students. It is part of the Twin Rivers Unified School District, and was formerly part of the Grant Unified School District.
  Fact 0.0: Rio Linda High School is a high school located in Rio Linda, Sacramento, CA.
  Fact 0.1: Rio Linda High School has an enrollment of 2,035 students.
  Fact 0.2: Rio Linda High School is part of the Twin Rivers Unified School District.
  Fact 0.3: Rio Linda High School was formerly part of the Grant Unified School District.
Sentence 1: The composition of the House is established by Article One of the United States Constitution. The House is composed of Representatives who sit in congressional districts that are allocated to each of the 50 states on a basis of population as measured by the U.S. Census, with each district entitled to one representative. Since its inception in 1789, all Representatives have been directly elected. The total number of voting representatives is fixed by law at 435. As of the 2010 Census, the largest delegation is that of California, with fifty - three representatives. Seven states have the smallest delegation possible, a single representative: Alaska, Delaware, Montana, North Dakota, South Dakota, Vermont, and Wyoming.
  Fact 1.0: The composition of the House is established by Article One of the United States Constitution.
  Fact 1.1: The House is composed of Representatives who sit in congressional districts.
  Fact 1.2: The congressional districts are allocated to each of the 50 states on a basis of population as measured by the U.S. Census.
  Fact 1.3: Each congressional district is entitled to one representative.
  Fact 1.4: Since its inception in 1789, all Representatives have been directly elected.
  Fact 1.5: The total number of voting representatives is fixed by law at 435.
  Fact 1.6: As of the 2010 Census, the largest delegation is that of California, with fifty-three representatives.
  Fact 1.7: Seven states have the smallest delegation possible, a single representative.
  Fact 1.8: The seven states with a single representative are Alaska, Delaware, Montana, North Dakota, South Dakota, Vermont, and Wyoming.
Sentence 2: The history of Sacramento, California, began with its founding by Samuel Brannan and John Augustus Sutter, Jr. in 1848 around an embarcadero that his father, John Sutter, Sr. constructed at the confluence of the American and Sacramento Rivers a few years prior.
  Fact 2.0: The history of Sacramento, California, began with its founding by Samuel Brannan and John Augustus Sutter, Jr. in 1848.
  Fact 2.1: Sacramento was founded around an embarcadero.
  Fact 2.2: John Sutter, Sr. constructed the embarcadero a few years before 1848.
  Fact 2.3: The embarcadero is at the confluence of the American and Sacramento Rivers.
Sentence 3: Rumors of the discovery of gold were confirmed in March 1848 by San Francisco newspaper publisher and merchant Samuel Brannan. Brannan hurriedly set up a store to sell gold prospecting supplies, and walked through the streets of San Francisco, holding aloft a vial of gold, shouting ``Gold! Gold! Gold from the American River! ''
  Fact 3.0: Rumors of the discovery of gold were confirmed in March 1848.
  Fact 3.1: Samuel Brannan, a San Francisco newspaper publisher and merchant, confirmed the rumors of gold.
  Fact 3.2: Brannan hurriedly set up a store to sell gold prospecting supplies.
  Fact 3.3: Brannan walked through the streets of San Francisco, holding aloft a vial of gold.
  Fact 3.4: Brannan shouted 'Gold! Gold! Gold from the American River!'

Retrieved items:
<item 1>
San Diego
The members of the city council are each elected from single member districts within the city. The mayor and city attorney are elected directly by the voters of
the entire city. The mayor, city attorney, and council members are elected to four-year terms, with a two-term limit. Elections are held on a non-partisan basis
per California state law; nevertheless, most officeholders do identify themselves as either Democrats or Republicans. In 2007, registered Democrats outnumbered
Republicans by about 7 to 6 in the city, and Democrats currently (as of 2015[update]) hold a 5-4 majority in the city council. The current mayor, Kevin
Faulconer, is a Republican.
</item 1>

<item 2>
Gold Hill, North Carolina
Gold Hill is a small unincorporated community in southeastern Rowan County, North Carolina near the Cabarrus County line. It is situated near the Yadkin River
and is served by U.S. Highway 52 and Old Beatty Ford Road. Gold was found in this small town outside Salisbury in the 19th century.
</item 2>

<item 3>
Salt Lake City
The Mormon pioneers organized a new state called Deseret and petitioned for its recognition in 1849. The United States Congress rebuffed the settlers in 1850
and established the Utah Territory, vastly reducing its size, and designated Fillmore as its capital city. Great Salt Lake City replaced Fillmore as the
territorial capital in 1858, and the name was later abbreviated to Salt Lake City. The city's population continued to swell with an influx of Mormon converts
and Gold Rush gold seekers, making it one of the most populous cities in the American Old West.
</item 3>

<item 4>
Idaho's at-large congressional district
From its admittance as a state in 1890 to 1913 Idaho was represented in the United States House of Representatives by one at-large representative. After the
1910 census Idaho was awarded a second seat starting with the 63rd Congress in 1913. However both seats continued to be elected at-large on a general ticket
until the election of 1918. Since that year the state has allocated two districts for its representatives.
</item 4>

<item 5>
Democratic Party of Oregon
The Democratic Party of Oregon, based in Portland, is the official Oregon affiliate of the United States Democratic Party. It is recognized by the state of
Oregon as a major political party, along with the Oregon Republican Party. The State Central Committee, made up of two delegates elected from each of Oregon's
36 counties and one additional delegate for every 15,000 registered Democrats, is the main authoritative body of the party. After Oregon was admitted into the
Union in 1859, the Democratic party controlled the state. Oregon elected twice as many Democrats as Republicans between 1859 and 1879 in statewide elections for
governor, secretary of state, state treasurer, and congressmen. The party holds 38 members in the State House that has 60 representatives total, and 18 members
in the State Senate, out of 30 delegates total. The party also holds the Governor's office (Kate Brown), Attorney General (Ellen Rosenblum), Labor Commissioner
(Val Hoyle), and State Treasurer (Tobias Read). The Democrats also have both U.S senate positions in their state and send four of the five U.S House
representatives from Oregon to D.C.
</item 5>

<item 6>
1886 United States House of Representatives elections
Elections to the United States House of Representatives were held in 1886 for Representatives to the 50th Congress, taking place in the middle of President
Grover Cleveland's first term.
</item 6>

<item 7>
United States Congress
The Congress meets in the United States Capitol in Washington, D.C. Both senators and representatives are chosen through direct election, though vacancies in
the Senate may be filled by a gubernatorial appointment. Congress has 535 voting members: 435 Representatives and 100 Senators. The House of Representatives has
six non-voting members representing Puerto Rico, American Samoa, Guam, the Northern Mariana Islands, the U.S. Virgin Islands, and Washington, D.C. in addition
to its 435 voting members. Although they can not vote, these members can sit on congressional committees and introduce legislation.
</item 7>

<item 8>
United States House of Representatives
As of December 2014, the annual salary of each Representative is $174,000. The Speaker of the House and the Majority and Minority Leaders earn more: $223,500
for the Speaker and $193,400 for their party leaders (the same as Senate leaders). A cost - of - living - adjustment (COLA) increase takes effect annually
unless Congress votes to not accept it. Congress sets members' salaries; however, the Twenty - seventh Amendment to the United States Constitution prohibits a
change in salary (but not COLA) from taking effect until after the next election of the whole House. Representatives are eligible for retirement benefits after
serving for five years. Outside pay is limited to 15% of congressional pay, and certain types of income involving a fiduciary responsibility or personal
endorsement are prohibited.
</item 8>

<item 9>
Mother lode
In the United States, Mother Lode is most famously the name given to a long alignment of hard - rock gold deposits stretching northwest - southeast in the
Sierra Nevada of California. It was discovered in the early 1850s, during the California gold rush. The California Mother Lode is a zone from 1.5 to 6
kilometres (0.93 to 3.73 mi) wide and 190 kilometres (120 mi) long, between Georgetown on the north and Mormon Bar on the south.
</item 9>

<item 10>
San Diego
Stockton and Kearny went on to recover Los Angeles and force the capitulation of Alta California with the "Treaty of Cahuenga" on January 13, 1847. As a result
of the Mexican–American War of 1846–48, the territory of Alta California, including San Diego, was ceded to the United States by Mexico, under the terms of the
Treaty of Guadalupe Hidalgo in 1848. The Mexican negotiators of that treaty tried to retain San Diego as part of Mexico, but the Americans insisted that San
Diego was "for every commercial purpose of nearly equal importance to us with that of San Francisco," and the Mexican-American border was eventually established
to be one league south of the southernmost point of San Diego Bay, so as to include the entire bay within the United States.
</item 10>

<item 11>
United States House of Representatives
The composition of the House is established by Article One of the United States Constitution. The House is composed of Representatives who sit in congressional
districts that are allocated to each of the 50 states on a basis of population as measured by the U.S. Census, with each district entitled to one
representative. Since its inception in 1789, all Representatives have been directly elected. The total number of voting representatives is fixed by law at 435.
As of the 2010 Census, the largest delegation is that of California, with fifty - three representatives. Seven states have the smallest delegation possible, a
single representative: Alaska, Delaware, Montana, North Dakota, South Dakota, Vermont, and Wyoming.
</item 11>

<item 12>
California Gold Rush
Rumors of the discovery of gold were confirmed in March 1848 by San Francisco newspaper publisher and merchant Samuel Brannan. Brannan hurriedly set up a store
to sell gold prospecting supplies, and walked through the streets of San Francisco, holding aloft a vial of gold, shouting ``Gold! Gold! Gold from the American
River! ''
</item 12>

<item 13>
Gold Hill Township, Gallatin County, Illinois
Gold Hill Township is one of ten townships in Gallatin County, Illinois, USA. As of the 2010 census, its population was 1,708 and it contained 811 housing
units.
</item 13>

<item 14>
Atlantic City, Wyoming
Atlantic City is a census-designated place (CDP) in Fremont County, Wyoming, United States. The population was 37 at the 2010 census. The community is a small
mining settlement in a gulch near South Pass in southwestern Wyoming. It was founded as a mining camp following the 1867 gold rush in the region. The town
declined following the end of the placer gold rush in the early 1870s, but continued to exist as advances in mining technology allowed further extraction of
gold. From the 1960s until 1983, it was the location of US Steel iron ore mine. The town is accessible by gravel roads from nearby Wyoming Highway 28.
</item 14>

<item 15>
Montana
However, at the state level, the pattern of split ticket voting and divided government holds. Democrats currently hold one of the state's U.S. Senate seats, as
well as four of the five statewide offices (Governor, Superintendent of Public Instruction, Secretary of State and State Auditor). The lone congressional
district has been Republican since 1996 and in 2014 Steve Daines won one of the state's Senate seats for the GOP. The Legislative branch had split party control
between the house and senate most years between 2004 and 2010, when the mid-term elections returned both branches to Republican control. The state Senate is, as
of 2015, controlled by the Republicans 29 to 21, and the State House of Representatives at 59 to 41.
</item 15>

<item 16>
Colorado Territory
A group of Cherokee crossed the South Platte and Cache la Poudre River valleys on their way to California in 1848 during the California Gold Rush. They reported
finding trace amounts of gold in the South Platte and its tributaries as they passed along the mountains. In the south, in the San Luis Valley, early Mexican
families established themselves in large land grants (later contested by the U.S.) from the Mexican government.
</item 16>

<item 17>
Crescent City, California
Crescent City (Chetco-Tolowa: "Taa-’at-dvn", Yurok: "Kohpey", Wiyot: "Daluwagh" ) is the county seat of, and only incorporated city in, Del Norte County,
California. Named for the crescent-shaped stretch of sandy beach south of the city, Crescent City had a total population of 7,643 in the 2010 census, up from
4,006 in the 2000 census. The population includes inmates at Pelican Bay State Prison, also within the city limits, and the former census-designated place
Crescent City North annexed to the city. The city is also the site of the Redwood National Park headquarters, as well as the historic Battery Point Light. Due
to the richness of the local Pacific Ocean waters and the related catch, and ease of access, Crescent City Harbor serves as home port for numerous commercial
fishing vessels.
</item 17>

<item 18>
Klondike Gold Rush
The Klondike Gold Rush was a migration by an estimated 100,000 prospectors to the Klondike region of the Yukon in north - western Canada between 1896 and 1899.
Gold was discovered there by local miners on August 16, 1896, and, when news reached Seattle and San Francisco the following year, it triggered a stampede of
prospectors. Some became wealthy, but the majority went in vain. It has been immortalized in photographs, books, films, and artifacts.
</item 18>

<item 19>
Gold Creek, Idaho
Gold Creek is an unincorporated community in Shoshone County, Idaho, United States. Gold Creek is located on the St. Joe River southeast of Wallace.
</item 19>

<item 20>
Melbourne
The discovery of gold in Victoria in mid 1851 led to the Victorian gold rush, and Melbourne, which served as the major port and provided most services for the
region, experienced rapid growth. Within months, the city's population had increased by nearly three-quarters, from 25,000 to 40,000 inhabitants. Thereafter,
growth was exponential and by 1865, Melbourne had overtaken Sydney as Australia's most populous city. Additionally, Melbourne along with the Victorian regional
cities of Ballarat and Geelong became the wealthiest cities in the world during the Gold Rush era.
</item 20>
=== END ITEM id=d538a372b9a31c38 ===

=== ITEM id=492775e12334e498 ===
Gold sentences and facts:
Sentence 0: Ten High is a brand of American whiskey first introduced in the 1930s by Hiram Walker & Sons, now produced by the Barton Brands division of the Sazerac Company. The name "Ten High" refers to a barrel storage location at least ten ricks high, as barrels in the upper part of the aging warehouse mature faster. Although the brand name evoked this storage method, the manufacturer did not actually promise that the brand was from barrels aged in such locations.
  Fact 0.0: Ten High is a brand of American whiskey.
  Fact 0.1: Ten High was first introduced in the 1930s.
  Fact 0.2: Ten High was first introduced by Hiram Walker & Sons.
  Fact 0.3: Ten High is now produced by the Barton Brands division of the Sazerac Company.
  Fact 0.4: The name Ten High refers to a barrel storage location at least ten ricks high.
  Fact 0.5: Barrels in the upper part of the aging warehouse mature faster.
  Fact 0.6: The brand name Ten High evoked the barrel storage method.
  Fact 0.7: The manufacturer did not actually promise that the Ten High brand was from barrels aged in such locations.
Sentence 1: Though Brazilians of at least partial African heritage make up a large percentage of the population, few blacks have been elected as politicians. The city of Salvador, Bahia, for instance, is 80% people of color, but voters have not elected a mayor of color. Journalists like to say that US cities with black majorities, such as Detroit and New Orleans, have not elected white mayors since after the civil rights movement, when the Voting Rights Act of 1965 protected the franchise for minorities, and blacks in the South regained the power to vote for the first time since the turn of the 20th century. New Orleans elected its first black mayor in the 1970s. New Orleans elected a white mayor after the widescale disruption and damage of Hurricane Katrina in 2005.
  Fact 1.0: Brazilians of at least partial African heritage make up a large percentage of the population of Brazil.
  Fact 1.1: Few blacks in Brazil have been elected as politicians.
  Fact 1.2: The city of Salvador, Bahia is 80% people of color.
  Fact 1.3: Voters in Salvador, Bahia have not elected a mayor of color.
  Fact 1.4: Journalists like to say that US cities with black majorities, such as Detroit and New Orleans, have not elected white mayors since after the civil rights movement.
  Fact 1.5: The Voting Rights Act of 1965 protected the franchise for minorities.
  Fact 1.6: Blacks in the South regained the power to vote for the first time since the turn of the 20th century.
  Fact 1.7: New Orleans elected its first black mayor in the 1970s.
  Fact 1.8: New Orleans elected a white mayor after the widescale disruption and damage of Hurricane Katrina in 2005.
Sentence 2: The Sazerac is a local New Orleans variation of a cognac or whiskey cocktail, named for the "Sazerac de Forge et Fils" brand of cognac brandy that served as its original main ingredient. The drink is most traditionally a combination of
  Fact 2.0: The Sazerac is a local New Orleans variation of a cognac or whiskey cocktail.
  Fact 2.1: The Sazerac is named for the Sazerac de Forge et Fils brand of cognac brandy.
  Fact 2.2: The Sazerac de Forge et Fils cognac brandy served as the Sazerac's original main ingredient.
  Fact 2.3: The Sazerac drink is most traditionally a combination of (the sentence ends here).

Retrieved items:
<item 1>
Auckland
In October 2010, Manukau City mayor Len Brown was elected mayor of the amalgamated Auckland Council. He was re-elected for a second term in October 2013. Brown
did not stand for re-election in the 2016 mayoral election, and was succeeded by successful candidate Phil Goff in October 2016. Twenty councillors make up the
remainder of the Auckland Council governing body, elected from thirteen electoral wards.
</item 1>

<item 2>
Richmond, Virginia
Richmond city government consists of a city council with representatives from nine districts serving in a legislative and oversight capacity, as well as a
popularly elected, at-large mayor serving as head of the executive branch. Citizens in each of the nine districts elect one council representative each to serve
a four-year term. Beginning with the November 2008 election Council terms was lengthened to 4 years. The city council elects from among its members one member
to serve as Council President and one to serve as Council Vice President. The city council meets at City Hall, located at 900 E. Broad St., 2nd Floor, on the
second and fourth Mondays of every month, except August.
</item 2>

<item 3>
Mayor of Jersey City, New Jersey
The Mayor of the City of Jersey City is the head of the executive branch of government of Jersey City, New Jersey, United States. The mayor has the duty to
enforce the municipal charter and ordinances; prepare the annual budget; appoint deputy mayors, department heads, and aides; and approve or veto ordinances
passed by the City Council. The mayor is popularly elected in a nonpartisan general election. The office is held for a four - year term without term limits,
although the current term is a four - and - a-half - year term, due to a change in election dates.
</item 3>

<item 4>
E. Denise Simmons
E. Denise Simmons is the former mayor of Cambridge, Massachusetts, having served her first mayoral term during the 2008–2009 term and she was the first openly
lesbian African-American mayor in the United States. The previous mayor of Cambridge, Kenneth Reeves, was the first openly gay African-American mayor in the
United States. As Cambridge mayor, Simmons served as head of the city's legislative body—while the non-elected city manager serves as the city's chief executive
officer.
</item 4>

<item 5>
Hardin Bigelow
Hardin Bigelow (1809 in Michigan Territory – November 27, 1850 in San Francisco, California) was the first elected mayor of the city of Sacramento, California,
which was known then as "Sacramento City." Bigelow's efforts to construct Sacramento's first levees won him enough support to become mayor in Sacramento's first
mayoral elections in February 1850. Bigelow served seven months, from April to November, before succumbing to cholera; while he was mayor, Sacramento averted
disaster in a potentially devastating flood, but fell victim to a series of April fires, a riot, and a cholera epidemic.
</item 5>

<item 6>
Black people
Though Brazilians of at least partial African heritage make up a large percentage of the population, few blacks have been elected as politicians. The city of
Salvador, Bahia, for instance, is 80% people of color, but voters have not elected a mayor of color. Journalists like to say that US cities with black
majorities, such as Detroit and New Orleans, have not elected white mayors since after the civil rights movement, when the Voting Rights Act of 1965 protected
the franchise for minorities, and blacks in the South regained the power to vote for the first time since the turn of the 20th century. New Orleans elected its
first black mayor in the 1970s. New Orleans elected a white mayor after the widescale disruption and damage of Hurricane Katrina in 2005.
</item 6>

<item 7>
James Hannell
James Hannell (1 December 1813 – 31 December 1876) was an auctioneer, publican, and Australian politician elected as a member of the New South Wales Legislative
Assembly, the first Mayor of Newcastle, and the first Mayor of Wickham.
</item 7>

<item 8>
Dunbar Hospital
The Dunbar Hospital was the first hospital for the black community in Detroit, Michigan. It is located at 580 Frederick Street, and is currently the
administrative headquarters of the Detroit Medical Society. It was listed on the National Register of Historic Places in 1979.
</item 8>

<item 9>
New York City
The present mayor is Bill de Blasio, the first Democrat since 1993. He was elected in 2013 with over 73% of the vote, and assumed office on January 1, 2014.
</item 9>

<item 10>
Detroit
Beginning with its incorporation in 1802, Detroit has had a total of 74 mayors. Detroit's last mayor from the Republican Party was Louis Miriani, who served
from 1957 to 1962. In 1973, the city elected its first black mayor, Coleman Young. Despite development efforts, his combative style during his five terms in
office was not well received by many suburban residents. Mayor Dennis Archer, a former Michigan Supreme Court Justice, refocused the city's attention on
redevelopment with a plan to permit three casinos downtown. By 2008, three major casino resort hotels established operations in the city.
</item 10>
=== END ITEM id=492775e12334e498 ===
