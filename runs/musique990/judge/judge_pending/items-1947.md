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

=== ITEM id=2933b7b53a95f173 ===
Gold sentences and facts:
Sentence 0: The phrase baby boom refers to a noticeable increase in the birth rate. The post-war population increase was described as a ``boom ''by various newspaper reporters, including Sylvia F. Porter in a column for the May 4, 1951, edition of the New York Post, based on the increase in the population of the U.S. of 2,357,000 in 1950. According to the Oxford English Dictionary, the first recorded use of`` baby boomer'' is from 1970 in an article in The Washington Post. Various authors have delimited the baby boom period differently. Landon Jones, in his book Great Expectations: America and the Baby Boom Generation (1980), defined the span of the baby - boom generation as extending from 1943 through 1960, when annual births increased over 4,000,000. Authors William Strauss and Neil Howe, well known for their generational theory, define the social generation of Boomers as that cohort born from 1943 to 1960, who were too young to have any personal memory of World War II, but old enough to remember the postwar American High.
  Fact 0.0: The phrase baby boom refers to a noticeable increase in the birth rate.
  Fact 0.1: The post-war population increase was described as a boom by various newspaper reporters.
  Fact 0.2: Sylvia F. Porter described the post-war population increase as a boom in a column.
  Fact 0.3: Sylvia F. Porter's column was in the May 4, 1951, edition of the New York Post.
  Fact 0.4: The described boom was based on a U.S. population increase of 2,357,000 in 1950.
  Fact 0.5: According to the Oxford English Dictionary, the first recorded use of 'baby boomer' is from 1970.
  Fact 0.6: The first recorded use of 'baby boomer' appeared in an article in The Washington Post.
  Fact 0.7: Various authors have delimited the baby boom period differently.
  Fact 0.8: Landon Jones wrote the book Great Expectations: America and the Baby Boom Generation in 1980.
  Fact 0.9: Landon Jones defined the span of the baby-boom generation as extending from 1943 through 1960.
  Fact 0.10: Annual births increased over 4,000,000 during 1943 through 1960.
  Fact 0.11: William Strauss and Neil Howe are well known for their generational theory.
  Fact 0.12: William Strauss and Neil Howe define the social generation of Boomers as the cohort born from 1943 to 1960.
  Fact 0.13: Boomers were too young to have any personal memory of World War II.
  Fact 0.14: Boomers were old enough to remember the postwar American High.
Sentence 1: The Washington Post is an American daily newspaper founded on December 6, 1877. It is the largest newspaper published in Washington, D.C., the capital city of the United States, and has a particular emphasis on national politics. Its slogan is ``Democracy Dies in Darkness. ''Daily broadsheet editions are printed for the District of Columbia, Maryland, and Virginia.
  Fact 1.0: The Washington Post is an American daily newspaper.
  Fact 1.1: The Washington Post was founded on December 6, 1877.
  Fact 1.2: The Washington Post is the largest newspaper published in Washington, D.C.
  Fact 1.3: Washington, D.C. is the capital city of the United States.
  Fact 1.4: The Washington Post has a particular emphasis on national politics.
  Fact 1.5: The Washington Post's slogan is "Democracy Dies in Darkness."
  Fact 1.6: The Washington Post prints daily broadsheet editions for the District of Columbia.
  Fact 1.7: The Washington Post prints daily broadsheet editions for Maryland.
  Fact 1.8: The Washington Post prints daily broadsheet editions for Virginia.

Retrieved items:
<item 1>
Haarlems Dagblad
The Haarlems Dagblad is a regional newspaper in Haarlem, Netherlands. It makes claim to being the newspaper with the oldest publishing history in the world,
even if this claim is based on its (forced) merger with another title.
</item 1>

<item 2>
Ypsilanti Courier
The Ypsilanti Courier is a weekly newspaper based in Ypsilanti, Michigan. The Ypsilanti Courier is part of Heritage Newspapers, a conglomerate of weekly
newspapers in Washtenaw County owned by 21st Century Media, part of Digital First Media. The newspaper provides news, life, sports and entertainment news from
Ypsilanti and Washtenaw County, Michigan.
</item 2>

<item 3>
Oklahoma City
There are numerous community and international newspapers locally that cater to the city's ethnic mosaic; such as The Black Chronicle, headquartered in the
Eastside, the OK VIETIMES and Oklahoma Chinese Times, located in Asia District, and various Hispanic community publications. The Campus is the student newspaper
at Oklahoma City University. Gay publications include The Gayly Oklahoman.
</item 3>

<item 4>
Curry Coastal Pilot
The "Curry Coastal Pilot is" a biweekly newspaper published in Brookings, Oregon, United States, since 1946. It is published on Wednesdays and Saturdays by
Western Communications and has a circulation of 5,223.
</item 4>

<item 5>
Snooper and Blabber
Snooper and Blabber is one of the sequences from "The Quick Draw McGraw Show". This show was produced by Hanna-Barbera between 1959 and 1962.
</item 5>

<item 6>
Bruce Chadwick
Bruce Chadwick spent 23 years as a journalist with the New York Daily News before earning a doctorate in American history in 1994 at Rutgers University, where
he now teaches part-time. Bruce Chadwick is also known as the world’s greatest professor.
</item 6>

<item 7>
The Herald-Press (Harvey, North Dakota)
The Herald-Press is a weekly newspaper published in Harvey, North Dakota in the United States. It was founded in 1985 by Charles Eldredge, who merged the
"Harvey Herald" with the "Wells County Free Press" of Fessenden. Eldredge retired in 2001. The paper's circulation is around 2,100.
</item 7>

<item 8>
Growing Up American
Growing Up American: How Vietnamese Children Adapt to Life in the United States, by Min Zhou and Carl L. Bankston III is one of the most influential books on
the Vietnamese American experience. Published in 1998 by the Russell Sage Foundation, it is widely used in college classes on international migration,
contemporary American history, and Asian Studies. The book emphasizes the role of Vietnamese communities in promoting the adaptation of Vietnamese American
young people.
</item 8>

<item 9>
Robin (character)
Robin is the name of several fictional superheroes appearing in American comic books published by DC Comics. The character was originally created by Bob Kane,
Bill Finger, and Jerry Robinson, to serve as a junior counterpart to the superhero Batman. The character's first incarnation, Dick Grayson, debuted in Detective
Comics # 38 (April 1940). Conceived as a way to attract young readership, Robin garnered overwhelmingly positive critical reception, doubling the sales of the
Batman titles. The early adventures of Robin included Star Spangled Comics # 65 -- 130 (1947 -- 1952), which was the character's first solo feature. Robin made
regular appearances in Batman related comic books and other DC Comics publications from 1940 through the early 1980s until the character set aside the Robin
identity and became the independent superhero Nightwing. The team of Batman and Robin has commonly been referred to as the Caped Crusaders or Dynamic Duo.
</item 9>

<item 10>
Lieutenant Boomer
Lieutenant Boomer, later known as Colonel Boomer, was a character on the 1978-1979 television series "Battlestar Galactica" and its spin-off series "Galactica
1980". He was portrayed on both series by Herbert Jefferson Jr. Boomer was a lieutenant in the Colonial Service, an officer with a background in engineering and
communications. He was also an ace Colonial Viper pilot, and had pulled a tour of duty in the frozen environment of Ice Station Thule; this made Boomer useful
for similar missions in the series, such as in the episode "Gun on Ice Planet Zero".
</item 10>

<item 11>
Boiron
Boiron () is a manufacturer of homeopathic products, headquartered in France and with an operating presence in 59 countries worldwide. It is the largest
manufacturer of homeopathic products in the world. In 2004, it employed a workforce of 2,779 and had a turnover of € 313 million. It is currently a member of
the CAC Small 90 stock index.
</item 11>

<item 12>
Baby boomers
The phrase baby boom refers to a noticeable increase in the birth rate. The post-war population increase was described as a ``boom ''by various newspaper
reporters, including Sylvia F. Porter in a column for the May 4, 1951, edition of the New York Post, based on the increase in the population of the U.S. of
2,357,000 in 1950. According to the Oxford English Dictionary, the first recorded use of`` baby boomer'' is from 1970 in an article in The Washington Post.
Various authors have delimited the baby boom period differently. Landon Jones, in his book Great Expectations: America and the Baby Boom Generation (1980),
defined the span of the baby - boom generation as extending from 1943 through 1960, when annual births increased over 4,000,000. Authors William Strauss and
Neil Howe, well known for their generational theory, define the social generation of Boomers as that cohort born from 1943 to 1960, who were too young to have
any personal memory of World War II, but old enough to remember the postwar American High.
</item 12>

<item 13>
Buffalo Braves
The Buffalo Braves were an American professional basketball franchise based in Buffalo, New York. The Braves competed in the National Basketball Association
(NBA) as a member club of the league's Eastern Conference Atlantic Division from 1970 until 1978. In 1978, Braves owner John Y. Brown Jr. swapped franchises
with then - Boston Celtics owner Irv Levin, who then moved the team to San Diego, where it was renamed the San Diego Clippers. The franchise moved to Los
Angeles in 1984, and is now known as the Los Angeles Clippers.
</item 13>

<item 14>
Boomi River
The Boomi River, an anabranch of the Barwon River and part of the Macintyre catchment within the Murray–Darling basin, is located in the north–western slopes
region of New South Wales, flowing downstream into the South Downs region of Queensland, Australia.
</item 14>

<item 15>
Linwood Boomer
Linwood Boomer (born October 9, 1955) is a Canadian - American television producer, writer, and former actor. He is known for playing the role of Adam Kendall
on the drama Little House on the Prairie, and for creating the Fox sitcom Malcolm in the Middle.
</item 15>

<item 16>
The Monterey County Herald
In December, 2013, the Herald's parent company Media News Group merged to become Digital First Media. In the year to come, the paper underwent a "reorganization
plan" which included a redesign of both the newspaper and website, the move of newspaper production out-of-area, as well as a change in editor.
</item 16>

<item 17>
Black people
By that time, the majority of black people in the United States were native-born, so the use of the term "African" became problematic. Though initially a source
of pride, many blacks feared that the use of African as an identity would be a hindrance to their fight for full citizenship in the US. They also felt that it
would give ammunition to those who were advocating repatriating black people back to Africa. In 1835, black leaders called upon Black Americans to remove the
title of "African" from their institutions and replace it with "Negro" or "Colored American". A few institutions chose to keep their historic names, such as the
African Methodist Episcopal Church. African Americans popularly used the terms "Negro" or "colored" for themselves until the late 1960s.
</item 17>

<item 18>
Hello
Hello, with that spelling, was used in publications in the US as early as the 18 October 1826 edition of the Norwich Courier of Norwich, Connecticut. Another
early use was an 1833 American book called The Sketches and Eccentricities of Col. David Crockett, of West Tennessee, which was reprinted that same year in The
London Literary Gazette. The word was extensively used in literature by the 1860s.
</item 18>

<item 19>
De Krant
Maandblad de Krant (formerly de Hollandse Krant) is a monthly magazine for Dutch immigrants in Canada and the United States. Since April 2008 it has been
published by Mokeham Publishing Inc. First in Penticton, British Columbia, in 2013 the publishing firm relocated to Oakville, Ontario. Previously it was
published by the Timmer Publishing Company in Langley. Maandblad de Krant is also known to its readers as De Krant, which is Dutch for "the Newspaper". It is
printed in a tabloid newspaper format and is the only North American publication that caters to Dutch immigrants. De Krant has a monthly column in West Frisian,
covering a quarter page. It is the only publication in North America that publishes original material in the West Frisian language.
</item 19>

<item 20>
The Big Arvo
The Big Arvo, originally titled The Big Breakfast, is an Australian television program that was broadcast on the Seven Network from 1999 until 2005. It began in
a morning timeslot under the name of "The Big Breakfast", before moving to the afternoon to make way for "AMV: All Music Video" and "Sunrise". The program was
presented by four hosts, who hosted the show in a large model bus. The program included segments such as "cool job" and "dare" to amuse younger viewers and to
teach viewers who had outgrown "Play School". It appeared in "K-Zone" magazine to celebrate 500 episodes.
</item 20>

<item 21>
Western Islands (publisher)
Western Islands is the publishing arm of the John Birch Society; it is located in Appleton, Wisconsin, USA, where the society has its headquarters.
</item 21>

<item 22>
The Boss Baby
The Boss Baby is a 2017 American computer - animated adventure comedy film loosely based on the 2010 picture book of the same name written and illustrated by
Marla Frazee and produced by DreamWorks Animation. It was directed by Tom McGrath and written by Michael McCullers, and stars the voices of Alec Baldwin as the
title character, along with Miles Bakshi, Steve Buscemi, Jimmy Kimmel, Lisa Kudrow, and Tobey Maguire. The plot follows a baby who is a secret agent in the war
between babies and puppies.
</item 22>

<item 23>
Warner Records
Warner Bros. Records Parent company Warner Music Group Founded March 19, 1958; 60 years ago (1958 - 03 - 19) Founder James Conkling Distributor (s) Self -
distributed (In the US) WEA International (Outside the US) Rhino Entertainment Company (Re-issues) Genre Various Country of origin United States Location
Burbank, California, U.S. Official website warnerbrosrecords.com
</item 23>

<item 24>
The Apple Dumpling Gang
The Apple Dumpling Gang is a 1971 novel by Jack Bickham, about a group of orphaned children during the California gold rush. They encounter a gambler who
reluctantly helps them, as well as a pair of hapless robbers who are after the gold the children have found.
</item 24>

<item 25>
Le Soir
Le Soir (, "The Evening") is a French-language daily Belgian newspaper. Founded in 1887 by Emile Rossel, it was intended as a politically-independent and
traditionally Liberal source of news. It is one of the most popular Francophone newspapers in Belgium, competing with "La Libre Belgique", and since 2005 has
appeared in Berliner format. It is owned by Rossel & Cie, which also owns several Belgian news outlets and the French paper "La Voix du Nord".
</item 25>

<item 26>
Bergensposten
Bergensposten is a defunct newspaper published in Bergen, Norway from 1 March 1854 until 1893 when it merged with "Bergens Tidende". The editor at the start was
Johannes Steen who later became prime minister of Norway.
</item 26>

<item 27>
The Washington Post
The Washington Post is an American daily newspaper founded on December 6, 1877. It is the largest newspaper published in Washington, D.C., the capital city of
the United States, and has a particular emphasis on national politics. Its slogan is ``Democracy Dies in Darkness. ''Daily broadsheet editions are printed for
the District of Columbia, Maryland, and Virginia.
</item 27>

<item 28>
20th Century Boy
Although the lyrical content of a lot of Marc Bolan's songs is ambiguous, analysis of the multi track recordings of 20th Century Boy reveals the first line of
the song to be ``Friends say it's fine, friends say it's good / Everybody says it's just like Robin Hood, ''and not the often misquoted``... just like rock 'n'
roll.''
</item 28>

<item 29>
The Breakfast Club (radio show)
The Breakfast Club is an American syndicated radio show based in New York City hosted by DJ Envy, Angela Yee and Charlamagne tha God. It currently airs in 50
plus markets around the country and on REVOLT every morning. Common topics of discussion on the show are celebrity gossip (especially in the hip hop industry),
progressive politics, sexual and dating issues.
</item 29>

<item 30>
The North Star (anti-slavery newspaper)
The North Star was a nineteenth - century anti-slavery newspaper published from the Talman Building in Rochester, New York by abolitionist Frederick Douglass.
The paper commenced publication on December 3, 1847 and ceased as The North Star in June 1851 when it merged with Gerrit Smith's Liberty Party Paper (based in
Syracuse, New York) to form Frederick Douglass' Paper. The North Star's slogan was ``Right is of no Sex -- Truth is of no Color -- God is the Father of us all,
and we are all Brethren. ''
</item 30>

<item 31>
William Bross Lloyd
William Bross Lloyd (February 24, 1875 – June 30, 1946) was an American attorney and political activist. The oldest son of the muckraking journalist Henry
Demarest Lloyd and Jessie Bross, daughter of "Chicago Tribune" founder William Bross, William Bross Lloyd is best remembered as a founding member and financial
angel of the fledgling Communist Labor Party of America, forerunner of the Communist Party USA.
</item 31>

<item 32>
Thelma, Kentucky
Thelma is an unincorporated community in Johnson County, Kentucky, United States. The community was originally known as Buskirk, after a local family. But, when
the community received its first post office on June 5, 1905, it was renamed Thelma after the daughter of Warren Meek. Meek was a successful pioneer in the
newspaper field in the Big Sandy Valley. B
</item 32>

<item 33>
Jack London
Stasz notes that in his memoirs, Chaney refers to London's mother Flora Wellman as having been his "wife"; he also cites an advertisement in which Flora called
herself "Florence Wellman Chaney".According to Flora Wellman's account, as recorded in the San Francisco Chronicle of June 4, 1875, Chaney demanded that she
have an abortion. When she refused, he disclaimed responsibility for the child. In desperation, she shot herself. She was not seriously wounded, but she was
temporarily deranged. After giving birth, Flora turned the baby over for care to Virginia Prentiss, an African-American woman and former slave. She was a major
maternal figure throughout London's life. Late in 1876, Flora Wellman married John London, a partially disabled Civil War veteran, and brought her baby John,
later known as Jack, to live with the newly married couple. The family moved around the San Francisco Bay Area before settling in Oakland, where London
completed public grade school.
</item 33>

<item 34>
Bouvier Beale
Beale was born on February 13, 1922, in New York City, New York. He was the youngest son of Phelan Beale Sr. and his wife Edith Ewing Bouvier Beale (known as
"Big Edie"), daughter of his father's law partner, John Vernou Bouvier Jr. Beale grew up at Grey Gardens at 3 West End Road in the wealthy Georgica Pond
neighborhood in East Hampton on Long Island. Beale was known as "Buddy" to his friends and family. He attended Westminster School in Simsbury, Connecticut.
</item 34>

<item 35>
La Stampa
La Stampa (meaning "The Press" in English) is an Italian daily newspaper published in Turin, Italy. It is distributed in Italy and other European nations. It is
one of the oldest newspapers in Italy.
</item 35>

<item 36>
David A. Galloway
David A. Galloway (born 1943), a Canadian, was the CEO of Torstar and was chairman of the board of Bank of Montreal from 2004 to 2012, which is also known as
BMO Financial Group.
</item 36>

<item 37>
Rajyasamacharam
Rajyasamacharam Editor Dr. Herman Gundert First issue June 1847 Final issue December 1850 Company Basal Evangelical Mission society (BMS) Country India Based in
Illikkunnu
</item 37>

<item 38>
South Bronx
The phrase ``The Bronx is burning, ''attributed to Howard Cosell during Game 2 of the 1977 World Series featuring the New York Yankees and Los Angeles Dodgers,
refers to the arson epidemic caused by the total economic collapse of the South Bronx during the 1970s. During the game, as ABC switched to a generic helicopter
shot of the exterior of Yankee Stadium, an uncontrolled fire could clearly be seen burning in the ravaged South Bronx surrounding the park, leading Cosell to
intone,`` There it is, ladies and gentlemen, the Bronx is burning.''
</item 38>

<item 39>
Chrétien DuBois
Several prominent Americans figure among Chretien du Bois' descendants, including former governor of Massachusetts William Floyd Weld, actor Marlon Brando, Jr.,
painter Mary Cassatt, journalist Maria Shriver (wife of California governor Arnold Schwarzenegger), Samuel Walton, General George Smith Patton III and film
director George Lucas. W. E. B. Du Bois is also said to be a descendant.
</item 39>

<item 40>
Roy MacSkimming
Born in Ottawa, Ontario and educated at the University of Toronto, MacSkimming broke into book publishing in 1964 at Clarke, Irwin and later co-founded New
Press, one of Canada's leading small presses of the 1970s. He has been books editor and literary columnist at "The Toronto Star", and has contributed to a
number of newspapers and periodicals, including "The Globe and Mail", "The Ottawa Citizen", "Maclean's" and "Saturday Night". MacSkimming has served as
publishing officer with the Canada Council for the Arts, and policy director of the Association of Canadian Publishers.
</item 40>

<item 41>
The Poor Boob
The Poor Boob is a lost 1919 American silent comedy film directed by Donald Crisp and written by Margaret Mayo, Z. Wall Covington and Gardner Hunting. The film
stars Bryant Washburn, Wanda Hawley, Richard Rosson, Theodore Roberts, Raymond Hatton, and Jay Dwiggins. The film was released on March 9, 1919, by Paramount
Pictures.
</item 41>

<item 42>
To Kill a Mockingbird
Born in 1926, Harper Lee grew up in the Southern town of Monroeville, Alabama, where she became close friends with soon-to-be famous writer Truman Capote. She
attended Huntingdon College in Montgomery (1944–45), and then studied law at the University of Alabama (1945–49). While attending college, she wrote for campus
literary magazines: Huntress at Huntingdon and the humor magazine Rammer Jammer at the University of Alabama. At both colleges, she wrote short stories and
other works about racial injustice, a rarely mentioned topic on such campuses at the time. In 1950, Lee moved to New York City, where she worked as a
reservation clerk for British Overseas Airways Corporation; there, she began writing a collection of essays and short stories about people in Monroeville.
Hoping to be published, Lee presented her writing in 1957 to a literary agent recommended by Capote. An editor at J. B. Lippincott , who bought the manuscript,
advised her to quit the airline and concentrate on writing. Donations from friends allowed her to write uninterrupted for a year.
</item 42>

<item 43>
Doughboy
Doughboy was an informal term for a member of the United States Army or Marine Corps. It was used as early as the Mexican–American War of 1846–1848, but today
it mainly refers to members of the American Expeditionary Forces in World War I. A popular mass-produced sculpture of the 1920s called the Spirit of the
American Doughboy shows a U.S. soldier in World War I uniform.
</item 43>

<item 44>
The Sun (United Kingdom)
Murdoch has responded to some of the arguments against the newspaper by saying that critics are "snobs" who want to "impose their tastes on everyone else",
while MacKenzie claims the same critics are people who, if they ever had a "popular idea", would have to "go and lie down in a dark room for half an hour". Both
have pointed to the huge commercial success of the Sun in this period and its establishment as Britain's top-selling newspaper, claiming that they are "giving
the public what they want". This conclusion is disputed by critics. John Pilger has said that a late-1970s edition of the Daily Mirror, which replaced the usual
celebrity and domestic political news items with an entire issue devoted to his own front-line reporting of the genocide in Pol Pot's Cambodia, not only outsold
The Sun on the day it was issued but became the only edition of the Daily Mirror to ever sell every single copy issued throughout the country, something never
achieved by The Sun.
</item 44>

<item 45>
Bakor Patel
Bakor Patel is children's literature character created by Hariprasad Vyas for funny animal stories published by "Gandiv", a children's biweekly in Gujarati
language published by Gandiv Sahitya Mandir, Surat, Gujarat, India. The humorous stories about Bakor Patel written by Vyas which first appeared in 1936 and
continued till 1955. The stories include other anthropomorphic characters including his wife, Shakri Patlani. The stories were accompanied with an illustration
and title printed in typical typography which were drawn by two Surat based artist brothers, Tansukh and Mansukh. The character became the icon of Gujarati
children's literature and was adapted into a children's play.
</item 45>

<item 46>
Nieuwsblad van het Noorden
The Nieuwsblad van het Noorden (; "Newspaper of the North") is a former regional daily newspaper from the city of Groningen in the Netherlands. It was published
from 1888 to 2002, when it was merged with the "Groninger Dagblad" and the "Drentse Courant" into the "Dagblad van het Noorden", which published its first
edition on 2 April 2002.
</item 46>

<item 47>
Bulletin Board (album)
Bulletin Board (Bell Records Catalog number: Bell #1137) is the eighth and last studio album recorded by The Partridge Family and originally released by Bell
Records. The album was recorded between July and September 1973 and released in October 1973. "Bulletin Board" was the first Partridge Family album to fail to
chart on the "Billboard" 200 album chart. "Looking For A Good Time" b/w "Money Money" was released as a single in November 1973 (Bell Records Catalog number:
Bell 45-414), but failed to chart. This was the last regular U.S. Partridge Family single.
</item 47>

<item 48>
The Baby-Sitters Club (TV series)
The Baby-Sitters Club is an American live action TV series based on Ann M. Martin's children's novel series of the same name. The series originally aired on HBO
from January to March 1990, and was produced by the Scholastic Corporation.
</item 48>

<item 49>
Murphy Brown
In the show's 1991 -- 92 season, Murphy became pregnant. When her baby's father (ex-husband and current underground radical Jake Lowenstein) expressed his
unwillingness to give up his own lifestyle to be a parent, Murphy chose to have the child and raise it alone. Another major fiction - reality blending came at
Murphy's baby shower: the invited guests were journalists Katie Couric, Joan Lunden, Paula Zahn, Mary Alice Williams and Faith Daniels, who treated the
fictional Murphy and Corky as friends and peers.
</item 49>

<item 50>
The Daily News (Palo Alto)
The Daily News, originally the Palo Alto Daily News, is a free newspaper owned by MediaNews Group and located in Menlo Park. It was formerly published seven
days a week and at one point had a circulation of 67,000 (a figure that included five zoned editions which no longer exist). The "Daily News" is distributed in
red newspaper racks and in stores, coffee shops, restaurants, schools and major workplaces. As of April 7, 2009 the paper ceased to be published as "The Palo
Alto Daily News" and was consolidated with other San Francisco Peninsula "Daily News" titles; it published five days a week, Tuesday through Saturday. Weekday
editions were delivered to selected homes. While continuing to publish daily online, "The Daily News" cut its print edition back to three days a week in 2013,
and one day a week in 2015.
</item 50>

<item 51>
The Big Story (radio and TV series)
The Big Story is an American radio and television crime drama which dramatized the true stories of real-life newspaper reporters. The only continuing character
was the narrator, Bob Sloane.
</item 51>

<item 52>
Rudy Boesch
Boesch was born and raised in Rochester, New York, and enlisted in the United States Navy at age 17. He became a Underwater Demolition Team (UDT) Frogman in
1951, serving on two UDT Teams. He was chosen as one of the first SEALs, becoming Chief of the Boat of newly created SEAL Team TWO in 1962. Starting in 1968 and
1970, Boesch completed two combat deployments during the Vietnam War, where he earned the Bronze Star for heroic action. During that time and later, Boesch set
physical and operational standards at SEAL Team TWO. In 1987, he became Senior Enlisted Advisor for United States Special Operations Command. Designated the
"Bullfrog", the longest-serving SEAL still on active duty, Boesch achieved considerable renown within the force for his physical fitness training regimens and
his military appearance. After 45 years of continuous service, he retired from the Navy in 1990 as a Master Chief Petty Officer.
</item 52>

<item 53>
Brian Moynihan
Brian Thomas Moynihan (born October 19, 1959) is an American lawyer, businessman and the chairman and CEO of Bank of America. He joined the board of directors,
following his promotion to president and CEO in 2010.
</item 53>

<item 54>
Better Living TV Theater
Better Living TV Theater was an early American television program originally broadcast on ABC and later on the now defunct DuMont Television Network. The
documentary series, featuring moderator Fischer Black, ran from 1953 to 1954. The ABC version was a summer replacement series which aired on Sunday afternoons.
The final ABC broadcast occurred on August 16, 1953.
</item 54>

<item 55>
Baby Buggy Bunny
Baby Buggy Bunny is a "Merrie Melodies" animated short directed by Chuck Jones and written by Michael Maltese, released in 1954. The story is about a dwarf
gangster named "Babyface" Finster (based on gangster Baby Face Nelson) who, after a clever bank robbery, loses his ill-gotten gains down Bugs Bunny's rabbit
hole, forcing him to don the disguise of an orphan baby to get it back.
</item 55>

<item 56>
Dirty Dancing
"Dirty Dancing" is based in large part on screenwriter Eleanor Bergstein's own childhood: she is the younger daughter of a Jewish doctor from New York and had
spent summers with her family in the Catskills where she participated in "Dirty Dancing" competitions; she was also nicknamed "Baby" herself as a girl. In 1980,
Bergstein wrote a screenplay for the Michael Douglas film, "It's My Turn", however the producers cut an erotic dancing scene from the script, prompting her to
conceive a new story that took inspiration from her youth dance competitions. In 1984, she pitched the idea to MGM executive Eileen Miselle, who liked it and
teamed Bergstein with producer Linda Gottlieb. They set the film in 1963, with the character of Baby based on Bergstein's own life and the character of Johnny
based on the stories of Michael Terrace, a dance instructor whom Bergstein met in the Catskills in 1985 while she was researching the story. She finished the
script in November 1985, but management changes at MGM put the script into turnaround, or limbo.
</item 56>

<item 57>
Born in the U.S.A. (song)
``Born in the U.S.A. ''is a 1984 song written and performed by Bruce Springsteen, and released on the album of the same name. One of Springsteen's best - known
singles, Rolling Stone ranked the song 275th on their list of`` The 500 Greatest Songs of All Time'', and in 2001, the RIAA's Songs of the Century placed the
song 59th (out of 365). The song addresses the harmful effects of the Vietnam War on Americans and the treatment of Vietnam veterans upon their return home. It
is an ironic retort to the indifference and hostility with which Vietnam veterans were met.
</item 57>

<item 58>
The Sun (United Kingdom)
The Sun has been openly antagonistic towards other European nations, particularly the French and Germans. During the 1980s and 1990s, the nationalities were
routinely described in copy and headlines as "frogs", "krauts" or "hun". As the paper is opposed to the EU it has referred to foreign leaders who it deemed
hostile to the UK in unflattering terms. Former President Jacques Chirac of France, for instance, was branded "le Worm". An unflattering picture of German
chancellor Angela Merkel, taken from the rear, bore the headline "I'm Big in the Bumdestag" (17 April 2006).
</item 58>

<item 59>
Boohbah
Boohbah is a British children's television programme created by Anne Wood. It premiered on 14 April 2003 on ITV in the United Kingdom, followed by its Nick Jr.
UK premiere on 30 September 2003. It aired in the United States on PBS Kids. The series is produced by Ragdoll Productions.
</item 59>

<item 60>
Bozeman, Montana
Bozeman is a city in and the seat of Gallatin County, Montana, United States. Located in southwest Montana, the 2010 census put Bozeman's population at 37,280
and by 2016 the population rose to 45,250, making it the fourth largest city in Montana. It is the principal city of the Bozeman, MT Micropolitan Statistical
Area, consisting of all of Gallatin County with a population of 97,304. It is the largest Micropolitan Statistical Area in Montana and is the third largest of
all of Montana's statistical areas.The city is named after John M. Bozeman who established the Bozeman Trail and was a founder of the town in August 1864. The
town became incorporated in April 1883 with a city council form of government and in January 1922 transitioned to its current city manager/city commission form
of government. Bozeman was elected an All-America City in 2001 by the National Civic League.Bozeman is home to Montana State University. The local newspaper is
the Bozeman Daily Chronicle, and the city is served by Bozeman Yellowstone International Airport.
</item 60>

<item 61>
Marvel Comics
While no other Timely character would achieve the success of these "big three", some notable heroes—many of which continue to appear in modern-day retcon
appearances and flashbacks—include the Whizzer, Miss America, the Destroyer, the original Vision, and the Angel. Timely also published one of humor cartoonist
Basil Wolverton's best-known features, "Powerhouse Pepper", as well as a line of children's funny-animal comics featuring popular characters like Super Rabbit
and the duo Ziggy Pig and Silly Seal.
</item 61>

<item 62>
Earl Pomerantz
Earl Pomerantz (born February 4, 1945 in Toronto, Ontario, Canada) is best known for his work as a television script writer. Pomerantz created the network
television series "Major Dad", "Family Man" and "Best of the West", and wrote scripts for such shows as "The Mary Tyler Moore Show", "The Bob Newhart Show",
"Taxi", "Cheers", "Newhart", "The Cosby Show" and "Major Dad". He has won two Primetime Emmy Awards, a Writers Guild of America Award, the Humanitas Prize and a
CableACE Award.
</item 62>

<item 63>
Kyunghyang Shinmun
The Kyunghyang Shinmun or Kyonghyang Sinmun is a major daily newspaper published in South Korea. It is based in Seoul. The name literally means "Urbi et Orbi
Daily News".
</item 63>

<item 64>
Adult contemporary music
One big impetus for the development of the AC radio format was that, when rock and roll music first became popular in the mid-1950s, many more conservative
radio stations wanted to continue to play current hit songs while shying away from rock. These middle of the road (or "MOR") stations also frequently included
older, pre-rock-era adult standards and big band titles to further appeal to adult listeners who had grown up with those songs.
</item 64>

<item 65>
Sunday Mercury (New York)
The Sunday Mercury (1839–1896) (sometimes referred to as the New York Sunday Mercury) was a weekly Sunday newspaper published in New York City that grew to
become the highest-circulation weekly newspaper (at least by its own claims) in the United States at its peak. It was known for publishing and popularizing the
work of many notable 19th-century writers, including Charles Farrar Browne and Robert Henry Newell, and was the first Eastern paper to publish Mark Twain. It
was also the first newspaper to provide regular coverage of baseball, and was popular for the extensive war correspondence from soldiers it published during the
Civil War.
</item 65>

<item 66>
Margaret Boozer
Margaret A Boozer (born 1966) is an American ceramist and sculpture artist, best known for her clay and ceramic compositions, or landscapes, that focus on the
individuality, history, and geology of the clay used as subject matters.
</item 66>

<item 67>
Daily Reporter (Greenfield, Indiana)
The Daily Reporter is an American daily newspaper published Mondays through Saturdays in Greenfield, Indiana. It is owned by Home News Enterprises.
</item 67>

<item 68>
Robert Smallwood
Smallwood moved to New Orleans where he worked for Burroughs Corporation (later Unisys after a merger with Sperry) implementing mainframe computer and document
management systems for commercial banks and the Federal Reserve Bank branch in New Orleans. Later he worked for Wang Laboratories where he implemented some of
the first commercially available document imaging systems, and law firm software.
</item 68>

<item 69>
Marketwired
Marketwired is a press release distribution service headquartered in Toronto, Ontario, Canada. Marketwired was founded in 1993 and incorporated in the U.S. in
1999. The company distributes press releases via traditional methods (Associated Press, Bloomberg, etc.) as well as new media methods and other services.
</item 69>

<item 70>
Boomhauer
Jeffrey Dexter ``Jeff ''Boomhauer III, commonly referred to as Boomhauer, is a fictional character in the Fox animated series King of the Hill. The character is
voiced by series creator Mike Judge, and is best known for his fast - paced voice and nearly incomprehensible speech.
</item 70>

<item 71>
Bob Cesca
Bob Cesca (born July 12, 1971) is an American director, producer, writer, actor, blogger and political commentator. He is the Managing Editor of "The Daily
Banter", a news and opinion site founded by Ben Cohen, where he also writes a daily political column. He's also a regular contributor for "Salon.com".
</item 71>

<item 72>
Florence Meyer
She was born in New York City, the eldest daughter of Eugene Meyer (1875–1959), future publisher of the Washington Post, and Agnes Elizabeth (Ernst) Meyer
(1887–1970). Her younger sister was the future Washington Post publisher Katharine Graham. Her father was Jewish and her mother was Lutheran, from a family of
German descent. Along with her four siblings, she was baptized as a Lutheran but attended an Episcopal church.
</item 72>

<item 73>
Hicky's Bengal Gazette
Hicky's Bengal Gazette or the Original Calcutta General Advertiser was an English language weekly newspaper published in Kolkata (then Calcutta), the capital of
British India. It was the first newspaper printed in Asia, and was published for two years, before the East India Company seized the newspaper's types and
printing press. Founded by James Augustus Hicky, a highly eccentric Irishman who had previously spent two years in jail for debt, the newspaper was a strong
critic of the administration of the Governor General Warren Hastings. The newspaper was important for its provocative journalism well before its time and its
fight for free expression in India.
</item 73>

<item 74>
Richmond, Virginia
The Richmond Times-Dispatch, the local daily newspaper in Richmond with a Sunday circulation of 120,000, is owned by BH Media, a subsidiary of Warren Buffett's
Berkshire Hathaway company. Style Weekly is a standard weekly publication covering popular culture, arts, and entertainment, owned by Landmark Communications.
RVA Magazine is the city's only independent art music and culture publication, was once monthly, but is now issued quarterly. The Richmond Free Press and the
Voice cover the news from an African-American perspective.
</item 74>

<item 75>
Seventeen (Tarkington novel)
Seventeen: A Tale of Youth and Summer Time and the Baxter Family Especially William is a humorous novel by Booth Tarkington that gently satirizes first love, in
the person of a callow 17-year-old, William Sylvanus Baxter. "Seventeen" takes place in a small city in the Midwestern United States shortly before World War I.
It was published as sketches in the "Metropolitan Magazine" in 1914, and collected in a single volume in 1916, when it was the bestselling novel in the United
States.
</item 75>

<item 76>
Vancouver Courier
The Vancouver Courier is a Canadian semiweekly local newspaper published in Vancouver, British Columbia, by the Van-Net chain owned by Glacier Media Group.
Currently, it is Canada's largest distributed community newspaper, with a weekly distribution of 265,000. The circulation estimate includes The "Vancouver
Courier", The "Vancouver Courier Downtown", and the "Vancouver Courier Westside", and The "Vancouver Courier Eastside" on Wednesdays.
</item 76>

<item 77>
American Bandstand
"American Bandstand" premiered locally in late March 1950 as Bandstand on Philadelphia television station WFIL-TV Channel 6 (now WPVI-TV), as a replacement for
a weekday movie that had shown predominantly British films. Hosted by Bob Horn as a television adjunct to his radio show of the same name on WFIL radio,
"Bandstand" mainly featured short musical films produced by Snader Telescriptions and Official Films, with occasional studio guests. This incarnation was an
early predecessor of sorts of the music video shows that became popular in the 1980s, featuring films that are themselves the ancestors of music videos.
</item 77>

<item 78>
NRC Handelsblad
NRC Handelsblad (), often abbreviated to NRC, is a daily evening newspaper published in the Netherlands by NRC Media. It is generally accepted as the country's
newspaper of record.
</item 78>

<item 79>
Ann Arbor, Michigan
The Ann Arbor News, owned by the Michigan-based Booth Newspapers chain, is the major daily newspaper serving Ann Arbor and the rest of Washtenaw County. The
newspaper ended its 174-year print run in 2009, due to economic difficulties. It was replaced by AnnArbor.com, but returned to a limited print publication under
its former name in 2013. Another Ann Arbor-based publication that has ceased production was the Ann Arbor Paper, a free monthly. Ann Arbor has been said to be
the first significant city to lose its only daily paper. The Ann Arbor Chronicle, an online newspaper, covered local news, including meetings of the library
board, county commission, and DDA until September 3, 2014.
</item 79>

<item 80>
Myron Orfield
Myron Orfield (born July 27, 1961) is an American law professor at the University of Minnesota, director of its Institute on Metropolitan Opportunity, and a
former non-resident senior fellow at the Brookings Institution. He has been called "the most influential social demographer in America's burgeoning regional
movement." Orfield teaches and writes in the fields of civil rights, state and local government, state and local finance, land use, questions of regional
governance, and the legislative process. He is known for developing a classification scheme for U.S. suburbs (based on stage of development, social stress and
fiscal capacity), documenting suburban racial change and resegregation, and for developing innovative regional land use, public finance, and governmental
reforms. He is a former member of the Minnesota Legislature, having served in both the state house (1991-2001) and senate (2001-2003) and is the younger brother
of Gary Orfield, a political scientist at UCLA.
</item 80>

<item 81>
Happy Birthday to You
None of the early appearances of the ``Happy Birthday to You ''lyrics included credits or copyright notices. The Summy Company registered a copyright in 1935,
crediting authors Preston Ware Orem and Mrs. R. R. Forman. In 1988, Warner / Chappell Music purchased the company owning the copyright for US $25 million, with
the value of`` Happy Birthday'' estimated at US $5 million. Based on the 1935 copyright registration, Warner claimed that the United States copyright will not
expire until 2030, and that unauthorized public performances of the song are illegal unless royalties are paid to Warner. In one specific instance in February
2010, the royalty for a single use was said to be US $700. By one estimate, the song is the highest - earning single song in history, with estimated earnings
since its creation of US $50 million. In the European Union, the copyright for the song expired on January 1, 2017.
</item 81>

<item 82>
The Sun (United Kingdom)
Politically, The Sun in the early Murdoch years, remained nominally Labour. It supported the Labour Party led by Harold Wilson in the 1970 General Election,
with the headline "Why It Must Be Labour" but by February 1974 it was calling for a vote for the Conservative Party led by Edward Heath while suggesting that it
might support a Labour Party led by James Callaghan or Roy Jenkins. In the October election an editorial asserted: "ALL our instincts are left rather than right
and we would vote for any able politician who would describe himself as a Social Democrat."
</item 82>

<item 83>
Inland Valley Daily Bulletin
Donrey Media formed the paper in 1990 by merging the "Progress Bulletin" of Pomona with "The Daily Report" of Ontario. Donrey had owned both papers since 1967.
It is now owned by Digital First Media, who took control of the paper from Donrey in 1999.
</item 83>

<item 84>
Database
As computers grew in speed and capability, a number of general-purpose database systems emerged; by the mid-1960s a number of such systems had come into
commercial use. Interest in a standard began to grow, and Charles Bachman, author of one such product, the Integrated Data Store (IDS), founded the "Database
Task Group" within CODASYL, the group responsible for the creation and standardization of COBOL. In 1971 the Database Task Group delivered their standard, which
generally became known as the "CODASYL approach", and soon a number of commercial products based on this approach entered the market.
</item 84>

<item 85>
The Bronx
Starting in the 1970s, the Bronx often symbolized violence, decay, and urban ruin. The wave of arson in the South Bronx in the 1960s and 1970s inspired the
observation that "The Bronx is burning": in 1974 it was the title of both a New York Times editorial and a BBC documentary film. The line entered the
pop-consciousness with Game Two of the 1977 World Series, when a fire broke out near Yankee Stadium as the team was playing the Los Angeles Dodgers. Numerous
fires had previously broken out in the Bronx prior to this fire. As the fire was captured on live television, announcer Howard Cosell is wrongly remembered to
have said something like, "There it is, ladies and gentlemen: the Bronx is burning". Historians of New York City frequently point to Cosell's remark as an
acknowledgement of both the city and the borough's decline. A new feature-length documentary film by Edwin Pagan called Bronx Burning is in production in 2006,
chronicling what led up to the numerous arson-for-insurance fraud fires of the 1970s in the borough.
</item 85>

<item 86>
The Young and the Restless
The Young and the Restless (often abbreviated as Y&R) is an American television soap opera created by William J. Bell and Lee Phillip Bell for CBS. The show is
set in a fictionalized version of Genoa City, Wisconsin. First broadcast on March 26, 1973, "The Young and the Restless" was originally broadcast as half-hour
episodes, five times a week. The show expanded to one-hour episodes on February 4, 1980. In 2006, the series began airing encore episodes weeknights on SOAPnet
until 2013, when it moved to TVGN (now Pop). As of July 1, 2013, Pop still airs the encore episodes on weeknights. The series is also syndicated
internationally.
</item 86>

<item 87>
Politics Daily
Politics Daily was an American political journalism web site launched by AOL News in April 2009. It described itself as a "political news magazine for the
general reader."
</item 87>

<item 88>
Jules Witcover
Witcover was born in Union City, New Jersey. Witcover began working in Washington for Newhouse Newspapers in 1954. He was reportedly steps away from where
Robert F. Kennedy was shot in 1968. He was also one of the reporters featured in the 1972 book on campaign journalism, "The Boys on the Bus", and eventually
came to be seen as a "journalistic institution," according to media critic Howard Kurtz.
</item 88>

<item 89>
Batman (comic book)
Batman is an ongoing American comic book series featuring the DC Comics hero of the same name. The character first appeared in Detective Comics # 27 (cover
dated May 1939). Batman proved to be so popular that a self - titled ongoing comic book series began publication with a cover date of Spring 1940. It was first
advertised in early April 1940, one month after the first appearance of his new sidekick, Robin, the Boy Wonder.
</item 89>

<item 90>
Linwood Boomer
Linwood Boomer (born October 9, 1955) is a Canadian - American television producer, writer, and former actor. He is well known for playing the role of Adam
Kendall on the drama Little House on the Prairie, and for creating the Fox sitcom Malcolm in the Middle.
</item 90>

<item 91>
Tim Long
Tim Long (born June 14, 1969) is a comedy writer born in Brandon, Manitoba, Canada. Tim calls Exeter, Ontario, Canada his home town and has written for "The
Simpsons", "Politically Incorrect", "Spy Magazine" and the "Late Show with David Letterman". Currently credited as a consulting producer on "The Simpsons", Long
was - until Season 20 - credited as an executive producer. His work has also recently appeared in the New York Times and The New Yorker. He also wrote the
episode "Mr Roboto" for YTV's "Mr. Young".
</item 91>

<item 92>
The Boss Baby
The Boss Baby is a 2017 American computer - animated comedy film loosely based on the 2010 picture book of the same name by Marla Frazee and produced by
DreamWorks Animation. Directed by Tom McGrath and written by Michael McCullers, the film stars the voices of Alec Baldwin as the title character, along with
Miles Bakshi, Steve Buscemi, Jimmy Kimmel, Lisa Kudrow, and Tobey Maguire. The plot follows a baby who is a secret agent in the war for adults' love between
babies and puppies.
</item 92>

<item 93>
The Globe and Mail
The Globe and Mail is a Canadian newspaper printed in five cities in western and central Canada. With a weekly readership of 2,018,923 in 2015, it is Canada's
most widely read newspaper on weekdays and Saturdays, although it falls slightly behind the Toronto Star in overall weekly circulation because the Star
publishes a Sunday edition while the Globe does not. The Globe and Mail is regarded by some as Canada's ``newspaper of record ''. The newspaper is owned by The
Woodbridge Company, based in Toronto.
</item 93>

<item 94>
Tom Browne (trumpeter)
Tom Browne (born October 30, 1954 in Queens, New York, United States) is an American jazz trumpeter, who rose to prominence first through his early work with
Sonny Fortune, and scored two major hits in 1980 and 1981: the No. 1 US "Billboard" R&B single "Funkin' for Jamaica (N.Y.)" and the No. 4 US R&B single, "Thighs
High (Grip Your Hips and Move)". Later in 1982 he released a minor hit called, "Fungi Mama (bebopafunkadiscolypso)" which was also recorded on the Arista record
label. It reached number 58 in the UK chart.
</item 94>

<item 95>
Mark Starowicz
Born in Worksop, England, the son of Polish émigrés, he and his family immigrated to Montreal in 1954. He attended Loyola High School and received a B.A. from
McGill University in 1968. In 1964, he started as a reporter for the "Montreal Gazette". He moved to the "McGill Daily" in 1968 and to the "Toronto Star" in
1969.
</item 95>

<item 96>
Superman
Superman debuted as the cover feature of the anthology Action Comics # 1 (cover - dated June 1938 and published on April 18, 1938). The series was an immediate
success, and reader feedback showed it was because of the Superman character. In June 1939, Detective Comics began a sister series, Superman, dedicated
exclusively to the character. Action Comics eventually became dedicated to Superman stories too, and both it and Superman have been published without
interruption since 1938 (ignoring changes to the titles and numbering). A large number of other series and miniseries have been published as well. Superman has
also appeared as a regular or semi-regular character in a number of superhero team series, such as Justice League of America and World's Finest Comics, and in
spin - off series such as Supergirl. Sales of Action Comics and Superman declined steadily from the 1950s, but rose again starting in 1987. Superman # 75 (Nov
1992) sold over 6 million copies, making it the best - selling issue of a comic book of all time, thanks to a media sensation over the possibly permanent death
of the character in that issue.
</item 96>

<item 97>
Alfred E. Neuman
Alfred E. Neuman is the fictitious mascot and cover boy of the American humor magazine Mad. The character's face had drifted through U.S. iconography for
decades before being claimed by Mad editor Harvey Kurtzman in 1954 and later named by the magazine's second editor Al Feldstein in 1956. Since his debut in Mad,
Neuman's likeness has appeared on the cover of all but a handful of the magazine's 550 + issues, distinguished by jug ears, a missing front tooth, and one eye
lower than the other. His face is rarely seen in profile; he has virtually always been shown in front view, directly from behind, or in silhouette.
</item 97>

<item 98>
Bob Shad
Robert "Bob" Shad (born Abraham Shadrinsky; February 12, 1920 – March 13, 1985) was an American record producer and record label owner. He produced the first
album by Big Brother and the Holding Company (featuring Janis Joplin). Among his more successful labels were Time Records, Brent Records, and Mainstream
Records.
</item 98>

<item 99>
Pierre Berton
Like his father, Pierre Berton worked in Klondike mining camps during his years as a history major at the University of British Columbia, where he also worked
on the student paper "The Ubyssey". He spent his early newspaper career in Vancouver, where at 21 he was the youngest city editor on any Canadian daily,
replacing editorial staff that had been called up during the Second World War.
</item 99>

<item 100>
Kangaroo court
The term kangaroo court is often erroneously believed to have its origin from Australia's courts while it was a penal colony. However, the first published
instance of the term is from an American source in the year 1853. Some sources suggest that it may have been popularized during the California Gold Rush of
1849, along with mustang court, as a description of the hastily carried - out proceedings used to deal with the issue of claim jumping miners. Ostensibly the
term comes from the notion of justice proceeding ``by leaps '', like a kangaroo -- in other words,`` jumping over'' (intentionally ignoring) evidence that would
be in favour of the defendant. Another possibility is that the phrase could refer to the pouch of a kangaroo, meaning the court is in someone's pocket. The
phrase is popular in the UK, US, Australia and New Zealand and is still in common use.
</item 100>
=== END ITEM id=2933b7b53a95f173 ===

=== ITEM id=b6bf3df3278bc55a ===
Gold sentences and facts:
Sentence 0: Celebrity Big Brother also known as Big Brother: Celebrity Edition is a spin - off series of the American reality television series Big Brother. This season will air during the winter of the 2017 -- 18 network television season on CBS and will be the second U.S. Big Brother season to air outside the usual summer television season, the first being Big Brother 9 in 2008. Julie Chen will return as host, with Allison Grodner and Rich Meehan returning as executive producers. The season will be produced by Fly on the Wall Entertainment in association with Endemol Shine North America. CBS announced that the series is set to premiere on February 7, 2018 and conclude on February 25, 2018.
  Fact 0.0: Celebrity Big Brother, also known as Big Brother: Celebrity Edition, is a spin-off series of the American reality television series Big Brother.
  Fact 0.1: The Celebrity Big Brother season will air during the winter of the 2017-18 network television season on CBS.
  Fact 0.2: The Celebrity Big Brother season will be the second U.S. Big Brother season to air outside the usual summer television season.
  Fact 0.3: The first U.S. Big Brother season to air outside the usual summer television season was Big Brother 9 in 2008.
  Fact 0.4: Julie Chen will return as host of Celebrity Big Brother.
  Fact 0.5: Allison Grodner will return as an executive producer of Celebrity Big Brother.
  Fact 0.6: Rich Meehan will return as an executive producer of Celebrity Big Brother.
  Fact 0.7: Celebrity Big Brother will be produced by Fly on the Wall Entertainment in association with Endemol Shine North America.
  Fact 0.8: CBS announced that Celebrity Big Brother is set to premiere on February 7, 2018.
  Fact 0.9: CBS announced that Celebrity Big Brother is set to conclude on February 25, 2018.
Sentence 1: Undercovers is an American action spy television series created by J. J. Abrams and Josh Reims that aired NBC from September 22 to December 29, 2010. They were executive producers of the pilot along with Abrams' frequent collaborator Bryan Burk.
  Fact 1.0: Undercovers is an American action spy television series.
  Fact 1.1: Undercovers was created by J. J. Abrams and Josh Reims.
  Fact 1.2: Undercovers aired on NBC from September 22 to December 29, 2010.
  Fact 1.3: J. J. Abrams and Josh Reims were executive producers of the Undercovers pilot.
  Fact 1.4: Bryan Burk was an executive producer of the Undercovers pilot.
  Fact 1.5: Bryan Burk is a frequent collaborator of J. J. Abrams.
Sentence 2: The television industry developed in New York and is a significant employer in the city's economy. The three major American broadcast networks are all headquartered in New York: ABC, CBS, and NBC. Many cable networks are based in the city as well, including MTV, Fox News, HBO, Showtime, Bravo, Food Network, AMC, and Comedy Central. The City of New York operates a public broadcast service, NYCTV, that has produced several original Emmy Award-winning shows covering music and culture in city neighborhoods and city government.
  Fact 2.0: The television industry developed in New York.
  Fact 2.1: The television industry is a significant employer in New York City's economy.
  Fact 2.2: The three major American broadcast networks are all headquartered in New York.
  Fact 2.3: The three major American broadcast networks are ABC, CBS, and NBC.
  Fact 2.4: Many cable networks are based in New York City.
  Fact 2.5: Cable networks based in New York City include MTV, Fox News, HBO, Showtime, Bravo, Food Network, AMC, and Comedy Central.
  Fact 2.6: The City of New York operates a public broadcast service, NYCTV.
  Fact 2.7: NYCTV has produced several original Emmy Award-winning shows covering music and culture in city neighborhoods and city government.

Retrieved items:
<item 1>
Celebrity Big Brother (American TV series)
The main television coverage of Celebrity Big Brother was screened on CBS during the winter of the 2017 -- 18 network television season. CBS decided to schedule
the spin - off during the February 2018 sweeps period to counterprogram NBC's coverage of the 2018 Winter Olympics. Episodes aired on Sundays, Mondays,
Wednesdays, and Fridays with two special episodes on Thursday, February 8 and Saturday, February 24. All episodes aired for one hour and aired from 8: 00 - 9:
00 p.m. EST; the Friday episodes and the season finale, however, ran for two hours each (from 8: 00 - 10: 00 p.m. EST). The live Internet feeds returned for the
American version of Celebrity Big Brother as part of CBS All Access. Alongside the weekly shows on CBS, the companion series Big Brother: After Dark returned on
Pop under the title Celebrity Big Brother: After Dark. The show provided live coverage nightly from inside the House.
</item 1>

<item 2>
Celebrity Big Brother (American TV series)
Celebrity Big Brother also known as Big Brother: Celebrity Edition is a spin - off series of the American reality television series Big Brother. This season
will air during the winter of the 2017 -- 18 network television season on CBS and will be the second U.S. Big Brother season to air outside the usual summer
television season, the first being Big Brother 9 in 2008. Julie Chen will return as host, with Allison Grodner and Rich Meehan returning as executive producers.
The season will be produced by Fly on the Wall Entertainment in association with Endemol Shine North America. CBS announced that the series is set to premiere
on February 7, 2018 and conclude on February 25, 2018.
</item 2>

<item 3>
Ex on the Beach (American TV series)
Ex on the Beach Genre Reality game show Presented by Romeo Miller Country of origin United States Original language (s) English No. of seasons No. of episodes
10 Production Location (s) Hilo, Hawaii Release Original network MTV Original release April 19, 2018 (2018 - 04 - 19) -- present Chronology Related shows Are
You the One? The Bachelor The Bachelorette Bad Girls Club Big Brother The Challenge Vanderpump Rules External links Website
</item 3>

<item 4>
Arena Football League
For the 2013 season, the league's new national broadcast partner was the CBS Sports Network. CBSSN would air 19 regular season games and two playoff games. CBS
would also air the ArenaBowl, marking the first time since 2008 that the league's finale aired on network television. Regular season CBSSN broadcast games are
usually on Saturday nights. As the games are being shown live, the start times are not uniform as with most football broadcast packages, but vary with the time
zone in which the home team is located. This means that the AFL may appear either prior to or following the CBSSN's featured Major League Lacrosse game.
</item 4>

<item 5>
Bigg Boss
Bigg Boss is a Hindi (Bollywood) adaption of Big Brother created in Netherlands by John de Mol Jr., largely based on the Celebrity Big Brother model owned by
the Endemol Shine Group. The show was named Bigg Boss and a house was constructed for the purpose of the show at Lonavla in Maharashtra. Bigg Boss debuted on
television in 2006 through Sony Entertainment Television with Arshad Warsi as the host. The show gained popularity after Shilpa Shetty emerged as the winner in
Celebrity Big Brother 5 (UK) and replaced Warsi as the host in the second season of Bigg Boss. From the second season, the show has moved to Viacom 18's Colors.
</item 5>

<item 6>
Celebrity Big Brother (American TV series)
Celebrity Big Brother, also known as Big Brother: Celebrity Edition, is a spin - off series of the American reality television series Big Brother. This season
aired during the winter of the 2017 -- 18 network television season on CBS and was the second U.S. Big Brother season to air outside the usual summer television
season, the first being Big Brother 9 in 2008. Julie Chen returned as host, with Allison Grodner and Rich Meehan returning as executive producers. The season
was produced by Fly on the Wall Entertainment in association with Endemol Shine North America. The season premiered on February 7, 2018.
</item 6>

<item 7>
The Gossip Game
The Gossip Game is an American reality television series on VH1 that debuted on April 1, 2013, and chronicles the lives of seven media personalities who cover
the urban entertainment market and reside in New York City. Cast member Vivian Billings confirmed via her blog in June 2013 that the series will not be
returning for a second season.
</item 7>

<item 8>
Undercovers (TV series)
Undercovers is an American action spy television series created by J. J. Abrams and Josh Reims that aired NBC from September 22 to December 29, 2010. They were
executive producers of the pilot along with Abrams' frequent collaborator Bryan Burk.
</item 8>

<item 9>
Big Brother (American TV series)
The series currently has two spin - offs: Big Brother: Over The Top, which was the first reality game show to air exclusively on a streaming platform airing in
Fall 2016 on CBS's streaming service, CBS All Access; and Celebrity Big Brother, set to air on CBS in early 2018.
</item 9>

<item 10>
New York City
The television industry developed in New York and is a significant employer in the city's economy. The three major American broadcast networks are all
headquartered in New York: ABC, CBS, and NBC. Many cable networks are based in the city as well, including MTV, Fox News, HBO, Showtime, Bravo, Food Network,
AMC, and Comedy Central. The City of New York operates a public broadcast service, NYCTV, that has produced several original Emmy Award-winning shows covering
music and culture in city neighborhoods and city government.
</item 10>
=== END ITEM id=b6bf3df3278bc55a ===
