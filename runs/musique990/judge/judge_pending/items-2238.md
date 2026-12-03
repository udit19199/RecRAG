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

=== ITEM id=344f96325747e5f7 ===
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
Germany
Most of the Muslims are Sunnis and Alevites from Turkey, but there are a small number of Shi'ites, Ahmadiyyas and other denominations.Other religions comprising
less than one per cent of Germany's population are Buddhism with 270,000 adherents, Judaism with 200,000 adherents, and Hinduism with some 100,000 adherents.
All other religious communities in Germany have fewer than 50,000 adherents each.
</item 1>

<item 2>
Boston
According to a 2014 study by the Pew Research Center, 57% of the population of the city identified themselves as Christians, with 25% professing attendance at a
variety of churches that could be considered Protestant, and 29% professing Roman Catholic beliefs. while 33% claim no religious affiliation. The same study
says that other religions (including Judaism, Buddhism, Islam, and Hinduism) collectively make up about 10% of the population.
</item 2>

<item 3>
Cargo Records (UK)
Cargo Records is a record label based in London, England, which distributes musical recordings in the United Kingdom and Europe. The company currently
distributes records in a wide variety of genres, both as a label in its own right and as a distributor for other independent record labels.
</item 3>

<item 4>
Boston
Various LGBT publications serve the city's large LGBT (lesbian, gay, bisexual and transgender) community such as The Rainbow Times, the only minority and
lesbian-owned LGBT newsmagazine. Founded in 2006, The Rainbow Times is now based out of Boston, but serves all of New England.
</item 4>

<item 5>
Montana
Of Montana's 20 largest cities, Polson (15.7 percent), Havre (13.0 percent), Great Falls (5.0 percent), Billings (4.4 percent), and Anaconda (3.1 percent) had
the greatest percentage of Native American residents in 2010. Billings (4,619), Great Falls (2,942), Missoula (1,838), Havre (1,210), and Polson (706) have the
most Native Americans living there. The state's seven reservations include more than twelve distinct Native American ethnolinguistic groups.
</item 5>

<item 6>
Rebelle Records
Rebelle Records AB is a record label founded by Björn Afzelius in 1988. The name is a convergence of his two daughters' names "Rebecca" and "Isabelle". The
company, which holds the rights to all of Afzelius music is now located in Snekkersten, Denmark.
</item 6>

<item 7>
Santa Monica, California
Around the start of the 20th century, a growing population of Asian Americans lived in or near Santa Monica and Venice. A Japanese fishing village was located
near the Long Wharf while small numbers of Chinese lived or worked in both Santa Monica and Venice. The two ethnic minorities were often viewed differently by
White Americans who were often well-disposed towards the Japanese but condescending towards the Chinese. The Japanese village fishermen were an integral
economic part of the Santa Monica Bay community.
</item 7>

<item 8>
Estonian language
The Estonian dialects are divided into two groups – the northern and southern dialects, historically associated with the cities of Tallinn in the north and
Tartu in the south, in addition to a distinct kirderanniku dialect, that of the northeastern coast of Estonia.
</item 8>

<item 9>
Liberia
Numerous immigrants have come as merchants and become a major part of the business community, including Lebanese, Indians, and other West African nationals.
There is a high percentage of interracial marriage between ethnic Liberians and the Lebanese, resulting in a significant mixed-race population especially in and
around Monrovia. A small minority of Liberians of European descent reside in the country.[better source needed] The Liberian constitution restricts citizenship
to people of Black African descent.
</item 9>

<item 10>
Lisa Ekdahl (album)
Lisa Ekdahl is a 1994 Lisa Ekdahl studio album. For the album, she was awarded a Grammis Award in the "album of the year" category.
</item 10>

<item 11>
Meteor Records
The label was not a success and by 1956 it was clear that the growing teenage rock 'n roll market was not buying Southern based blues. In 1957 Meteor Records
issued its last recording and the Bihari brothers consolidated their labels in Los Angeles. The last issue by Meteor was in late 1957. Although the label did
not succeed economically, it was an innovative effort on the part of the Bihari brothers to broaden the musical base.
</item 11>

<item 12>
Egypt
Ethnic Egyptians are by far the largest ethnic group in the country, constituting 91% of the total population. Ethnic minorities include the Abazas, Turks,
Greeks, Bedouin Arab tribes living in the eastern deserts and the Sinai Peninsula, the Berber-speaking Siwis (Amazigh) of the Siwa Oasis, and the Nubian
communities clustered along the Nile. There are also tribal Beja communities concentrated in the south-eastern-most corner of the country, and a number of Dom
clans mostly in the Nile Delta and Faiyum who are progressively becoming assimilated as urbanisation increases.
</item 12>

<item 13>
Demographics of New Zealand
Age structure 0 -- 14 years 19.6% 15 -- 64 years 65.5% 65 and over 14.9% Sex ratio Total 0.97 males / female Under 15 1.05 males / female 15 -- 64 years 0.97
males / female 65 and over 0.87 males / female Nationality Nationality New Zealander Major ethnic European 74.0% Minor ethnic Māori 14.9% Asian 11.8% Pacific
peoples 7.4% Language Official English 96.1% Māori 3.7% New Zealand Sign Language 0.5%
</item 13>

<item 14>
Ashkenazi Jews
A 2010 study by Bray et al., using SNP microarray techniques and linkage analysis found that when assuming Druze and Palestinian Arab populations to represent
the reference to world Jewry ancestor genome, between 35 to 55 percent of the modern Ashkenazi genome can possibly be of European origin, and that European
"admixture is considerably higher than previous estimates by studies that used the Y chromosome" with this reference point. Assuming this reference point the
linkage disequilibrium in the Ashkenazi Jewish population was interpreted as "matches signs of interbreeding or 'admixture' between Middle Eastern and European
populations". On the Bray et al. tree, Ashkenazi Jews were found to be a genetically more divergent population than Russians, Orcadians, French, Basques,
Italians, Sardinians and Tuscans. The study also observed that Ashkenazim are more diverse than their Middle Eastern relatives, which was counterintuitive
because Ashkenazim are supposed to be a subset, not a superset, of their assumed geographical source population. Bray et al.
</item 14>

<item 15>
Multiracial Americans
Some multiracial individuals feel marginalized by U.S. society. For example, when applying to schools or for a job, or when taking standardized tests, Americans
are sometimes asked to check boxes corresponding to race or ethnicity. Typically, about five race choices are given, with the instruction to "check only one."
While some surveys offer an "other" box, this choice groups together individuals of many different multiracial types (ex: European Americans/African-Americans
are grouped with Asian/Native American Indians).
</item 15>

<item 16>
2011 Census of India
The religious data on India Census 2011 was released by the Government of India on 25 August 2015. Hindus are 79.8% (966.3 million), while Muslims are 14.23%
(172.2 million) in India. and Christians are 2.30% (28.7 million). According to the 2011 Census of India, there are 57,264 Parsis in India. For the first time,
a ``No religion ''category was added in the 2011 census. 2.87 million were classified as people belonging to`` No Religion'' in India in the 2011 census 0.24%
of India's population of 1.21 billion. Given below is the decade - by - decade religious composition of India until the 2011 census. There are six religions in
India that have been awarded ``National Minority ''status - Muslims, Christians, Sikhs, Jains, Buddhists and Parsis. Sunnis, Shias, Bohras, Agakhanis and
Ahmadiyyas were identified as sects of Islam in India.
</item 16>

<item 17>
Scratchie Records
Initially, Scratchie was based in Chicago and had distribution through Mercury Records, but a year of legal wrangling ended the pact after Universal merged with
Mercury's parent company, Polygram. Scratchie then signed a deal with New Line and moved to New York City.
</item 17>

<item 18>
Oklahoma City
There are numerous community and international newspapers locally that cater to the city's ethnic mosaic; such as The Black Chronicle, headquartered in the
Eastside, the OK VIETIMES and Oklahoma Chinese Times, located in Asia District, and various Hispanic community publications. The Campus is the student newspaper
at Oklahoma City University. Gay publications include The Gayly Oklahoman.
</item 18>

<item 19>
Ornament Records
Ornament Records is a German record label set up in 1972 by Siegfried A. "Ziggy" Christmann. It initially specialised in issuing live recordings of blues
artists who were touring Germany. Soon the label started releasing jazz and German (especially Moselle Franconian) folk music as well.
</item 19>

<item 20>
Jagged
Jagged is the fifteenth solo studio album by English musician Gary Numan, his first original album in over five years, following "Pure" in 2000. Stylistically
"Jagged" was a development of its predecessor's chorus-driven, anthemic industrial sound, utilising heavier electronics and more prominent live drumming.
Although reaction to the new record was predominantly positive, critical opinion was more heavily divided than had been the case with the almost universal
praise enjoyed by "Pure". Reaching number 59 in the UK album charts, "Jagged" charted no higher than the earlier release, some commentators and fans regarding
the long time between albums as a missed opportunity for consolidation in the wake of "Pure"'s reception and the number 13 UK chart position attained by Numan's
2003 single with Rico, "Crazier". "Jagged" was the first album issued on Numan's own Mortal Records label, licensed to Cooking Vinyl. The US release, on
Metropolis Records, included an alternate mix of "Fold" as a bonus track. In April Numan embarked on a tour of the UK, Europe and North America to promote the
album.
</item 20>

<item 21>
Ashkenazi Jews
Historical records show evidence of Jewish communities north of the Alps and Pyrenees as early as the 8th and 9th century. By the 11th century Jewish settlers,
moving from southern European and Middle Eastern centers, appear to have begun to settle in the north, especially along the Rhine, often in response to new
economic opportunities and at the invitation of local Christian rulers. Thus Baldwin V, Count of Flanders, invited Jacob ben Yekutiel and his fellow Jews to
settle in his lands; and soon after the Norman Conquest of England, William the Conqueror likewise extended a welcome to continental Jews to take up residence
there. Bishop Rüdiger Huzmann called on the Jews of Mainz to relocate to Speyer. In all of these decisions, the idea that Jews had the know-how and capacity to
jump-start the economy, improve revenues, and enlarge trade seems to have played a prominent role. Typically Jews relocated close to the markets and churches in
town centres, where, though they came under the authority of both royal and ecclesiastical powers, they were accorded administrative autonomy.
</item 21>

<item 22>
Black people
Though Brazilians of at least partial African heritage make up a large percentage of the population, few blacks have been elected as politicians. The city of
Salvador, Bahia, for instance, is 80% people of color, but voters have not elected a mayor of color. Journalists like to say that US cities with black
majorities, such as Detroit and New Orleans, have not elected white mayors since after the civil rights movement, when the Voting Rights Act of 1965 protected
the franchise for minorities, and blacks in the South regained the power to vote for the first time since the turn of the 20th century. New Orleans elected its
first black mayor in the 1970s. New Orleans elected a white mayor after the widescale disruption and damage of Hurricane Katrina in 2005.
</item 22>

<item 23>
Stockholm Mean Machines
Stockholm Mean Machines is the oldest and most successful football club in Sweden. The club was established in 1972, the same year the sport was introduced in
the country. They started playing in the Stockholm suburb of Danderyd. The ambition of the Stockholm Mean Machines has always been to be the premier team in
Sweden and in Europe, the men's team leads the nation in seasons played in the premier league in Sweden (Superserien) and its 11 national championships is also
most of any team. The ladies team is the reigning national champions. The club is also represented in all youth leagues (U11, U13, U15, U17 and U19).
</item 23>

<item 24>
WKDM
WKDM 1380 is a United States ethnic brokered radio station licensed to New York City. The station is owned by Multicultural Broadcasting and airs programming in
Mandarin Chinese, 24 hours a day from Monday to Friday. On the weekends, it broadcasts in Mexican Spanish for a Mexican audience. Its transmitting facility is
located in Carlstadt, New Jersey.
</item 24>

<item 25>
Eritrea
According to recent estimates, 50% of the population adheres to Christianity, Islam 48%, while 2% of the population follows other religions including
traditional African religion and animism. According to a study made by Pew Research Center, 63% adheres to Christianity and 36% adheres to Islam. Since May
2002, the government of Eritrea has officially recognized the Eritrean Orthodox Tewahedo Church (Oriental Orthodox), Sunni Islam, the Eritrean Catholic Church
(a Metropolitanate sui juris) and the Evangelical Lutheran church. All other faiths and denominations are required to undergo a registration process. Among
other things, the government's registration system requires religious groups to submit personal information on their membership to be allowed to worship.
</item 25>

<item 26>
Jews
Subsequent studies carried out by Feder et al. confirmed the large portion of non-local maternal origin among Ashkenazi Jews. Reflecting on their findings
related to the maternal origin of Ashkenazi Jews, the authors conclude "Clearly, the differences between Jews and non-Jews are far larger than those observed
among the Jewish communities. Hence, differences between the Jewish communities can be overlooked when non-Jews are included in the comparisons."
</item 26>

<item 27>
Närke and Värmland County
Närke and Värmland County () was the earlier name of Örebro County in Sweden, between 1634 and 1779. In that year Värmland ceded to form Värmland County. Since
Närke only corresponded the southern part of the remaining territory and the name was changed to reflect the city where the Governor resided, namely Örebro.
</item 27>

<item 28>
Onamia, Minnesota
As of the census of 2010, there were 878 people, 349 households, and 167 families residing in the city. The population density was 914.6 inhabitants per square
mile (353.1/km2). There were 398 housing units at an average density of 414.6 per square mile (160.1/km2). The racial makeup of the city was 83.0% White, 2.3%
African American, 9.9% Native American, 0.7% Asian, 0.3% from other races, and 3.8% from two or more races. Hispanic or Latino of any race were 1.7% of the
population.
</item 28>

<item 29>
Elk Point, South Dakota
As of the census of 2010, there were 1,963 people, 770 households, and 505 families residing in the city. The population density was 1,443.4 inhabitants per
square mile (557.3/km2). There were 830 housing units at an average density of 610.3 per square mile (235.6/km2). The racial makeup of the city was 97.0% White,
0.3% African American, 0.6% Native American, 0.2% Asian, 0.8% from other races, and 1.2% from two or more races. Hispanic or Latino of any race were 1.5% of the
population.
</item 29>

<item 30>
San Diego
0.5% Pacific Islander (0.2% Guamanian, 0.1% Samoan, 0.1% Native Hawaiian), 12.3% from other races, and 5.1% from two or more races. The ethnic makeup of the
city was 28.8% Hispanic or Latino (of any race); 24.9% of the total population were Mexican American, and 0.6% were Puerto Rican.
</item 30>

<item 31>
Sony Music
In 1964, CBS established its own UK distribution with the acquisition of Oriole Records. EMI continued to distribute Epic and Okeh label material on the
Columbia label in the UK until the distribution deal with EMI expired in 1968 when CBS took over distribution.
</item 31>

<item 32>
Strange Little Girl
"Strange Little Girl" by the Stranglers was released in the UK in 1982 as their last single while signed to Liberty Records (part of EMI). By the time of
release, the band had already decided to leave the label for Epic Records, and this last single was part of the severance deal, along with the compilation
album, "The Collection 1977-1982".
</item 32>

<item 33>
New Zealand
Christianity is the predominant religion in New Zealand, although its society is among the most secular in the world. In the 2013 census, 55.0% of the
population identified with one or more religions, including 49.0% identifying as Christians. Another 41.9% indicated that they had no religion. The main
Christian denominations are, by number of adherents, Roman Catholicism (12.6%), Anglicanism (11.8%), Presbyterianism (8.5%) and "Christian not further defined"
(i.e. people identifying as Christian but not stating the denomination, 5.5%). The Māori-based Ringatū and Rātana religions (1.4%) are also Christian in origin.
Immigration and demographic change in recent decades has contributed to the growth of minority religions, such as Hinduism (2.1%), Buddhism (1.5%), Islam (1.2%)
and Sikhism (0.5%). The Auckland Region exhibited the greatest religious diversity.
</item 33>

<item 34>
Melodifestivalen 2003
Melodifestivalen 2003 was the selection for the 43rd song to represent Sweden at the Eurovision Song Contest. It was the 42nd time that this system of picking a
song had been used. Five semi-finals had taken place to select the ten songs for the final, in Jönköping, Gothenburg, Luleå, Sundsvall and a Second Chance round
in Stockholm. The final was broadcast on SVT1 and Sveriges Radio's P4 network. The show was watched by 1,230,751 people.
</item 34>

<item 35>
Somalis
While the distribution of Somalis per country in Europe is hard to measure because the Somali community on the continent has grown so quickly in recent years,
an official 2010 estimate reported 108,000 Somalis living in the United Kingdom. Somalis in Britain are largely concentrated in the cities of London, Sheffield,
Bristol, Birmingham, Cardiff, Liverpool, Manchester, Leeds, and Leicester, with London alone accounting for roughly 78% of Britain's Somali population. There
are also significant Somali communities in Sweden: 57,906 (2014); the Netherlands: 37,432 (2014); Norway: 38,413 (2015); Denmark: 18,645 (2014); and Finland:
16,721 (2014).
</item 35>

<item 36>
Atlantic City, New Jersey
At the 2010 United States Census, there were 39,558 people, 15,504 households, and 8,558 families residing in the city. The population density was 3,680.8 per
square mile (1,421.2/km2). There were 20,013 housing units at an average density of 1,862.2 per square mile (719.0/km2). The racial makeup of the city was
26.65% (10,543) White, 38.29% (15,148) Black or African American, 0.61% (242) Native American, 15.55% (6,153) Asian, 0.05% (18) Pacific Islander, 14.03% (5,549)
from other races, and 4.82% (1,905) from two or more races. Hispanics or Latinos of any race were 30.45% (12,044) of the population.
</item 36>

<item 37>
Estonia
The capital of Danish Estonia (Danish: Hertugdømmet Estland) was Reval (Tallinn), founded at the place of Lyndanisse after the invasion of 1219. The Danes built
the fortress of Castrum Danorum at Toompea Hill. Estonians still call their capital "Tallinn", which according to legend derives from Taani linna (meaning
Danish town or castle). Reval was granted Lübeck city rights (1248) and joined the Hanseatic League. Even today, Danish influence can be seen in heraldic
symbols. The Danish cross is on the city of Tallinn's coat of arms, and Estonia's coat of arms displays three lions similar to those found on the Danish coat of
arms.
</item 37>

<item 38>
Lateduster
Lateduster is an American instrumental music group from Minneapolis, Minnesota. It was most active between 1999 and 2003, with reunion shows in 2005 and 2011.
The band's core members were Andrew Broder, Martin Dosh, JG Everest and Bryan Olson.
</item 38>

<item 39>
Swedish Livonia
Swedish Livonia () was a dominion of the Swedish Empire from 1629 until 1721. The territory, which constituted the southern part of modern Estonia (including
the island of Ösel ceded by Denmark after the Treaty of Brömsebro) and the northern part of modern Latvia (the Vidzeme region), represented the conquest of the
major part of the Polish-Lithuanian Duchy of Livonia during the 1600–1629 Polish-Swedish War. Parts of Livonia and the city of Riga were under Swedish control
as early as 1621 and the situation was formalized in Truce of Altmark 1629, but the whole territory was not ceded formally until the Treaty of Oliva in 1660.
The minority part of the Wenden Voivodeship retained by the Polish–Lithuanian Commonwealth was renamed the Inflanty Voivodeship (""Livonian Principality""),
which today corresponds to the Latgale region of Latvia.
</item 39>

<item 40>
Switzerland
In 2012, resident foreigners made up 23.3% of the population. Most of these (64%) were from European Union or EFTA countries. Italians were the largest single
group of foreigners with 15.6% of total foreign population. They were closely followed by Germans (15.2%), immigrants from Portugal (12.7%), France (5.6%),
Serbia (5.3%), Turkey (3.8%), Spain (3.7%), and Austria (2%). Immigrants from Sri Lanka, most of them former Tamil refugees, were the largest group among people
of Asian origin (6.3%). Additionally, the figures from 2012 show that 34.7% of the permanent resident population aged 15 or over in Switzerland, i.e. 2,335,000
persons, had an immigrant background. A third of this population (853,000) held Swiss citizenship. Four fifths of persons with an immigration background were
themselves immigrants (first generation foreigners and native-born and naturalised Swiss citizens), whereas one fifth were born in Switzerland (second
generation foreigners and native-born and naturalised Swiss citizens).
</item 40>

<item 41>
Race and ethnicity in the United States Census
President Franklin D. Roosevelt promoted a "good neighbor" policy that sought better relations with Mexico. In 1935 a federal judge ruled that three Mexican
immigrants were ineligible for citizenship because they were not white, as required by federal law. Mexico protested, and Roosevelt decided to circumvent the
decision and make sure the federal government treated Hispanics as white. The State Department, the Census Bureau, the Labor Department, and other government
agencies therefore made sure to uniformly classify people of Mexican descent as white. This policy encouraged the League of United Latin American Citizens in
its quest to minimize discrimination by asserting their whiteness.
</item 41>

<item 42>
EmArcy Records
EmArcy Records is a jazz record label founded in 1954 by Mercury Records, and today a European jazz label owned by Universal Music Group. The name is a phonetic
spelling of "MRC", the initials for Mercury Record Company.
</item 42>

<item 43>
Łódź Ghetto
The Łódź Ghetto or Litzmannstadt Ghetto (after the Nazi German name of Łódź) was a World War II ghetto established by the Nazi German authorities for Polish
Jews and Roma following the 1939 invasion of Poland. It was the second-largest ghetto in all of German-occupied Europe after the Warsaw Ghetto. Situated in the
city of Łódź, and originally intended as a preliminary step upon a more extensive plan of creating the "Judenfrei" province of Warthegau, the ghetto was
transformed into a major industrial centre, manufacturing war supplies for Nazi Germany and especially for the German Army. The number of people incarcerated in
it was augmented further by the Jews deported from the Third Reich territories.
</item 43>

<item 44>
Myanmar
The Burmese regime has attempted to forcibly expel Rohingya and bring in non-Rohingyas to replace them—this policy has resulted in the expulsion of
approximately half of the 800,000 Rohingya from Burma, while the Rohingya people have been described as "among the world's least wanted" and "one of the world's
most persecuted minorities." But the origin of ‘most persecuted minority’ statement is unclear.
</item 44>

<item 45>
Greece
Near the northern Greek borders there are also some Slavic–speaking groups, locally known as Slavomacedonian-speaking, most of whose members identify ethnically
as Greeks. Their dialects can be linguistically classified as forms of either Macedonian Slavic or Bulgarian. It is estimated that after the population
exchanges of 1923, Macedonia had 200,000 to 400,000 Slavic speakers. The Jewish community in Greece traditionally spoke Ladino (Judeo-Spanish), today maintained
only by a few thousand speakers. Other notable minority languages include Armenian, Georgian, and the Greco-Turkic dialect spoken by the Urums, a community of
Caucasus Greeks from the Tsalka region of central Georgia and ethnic Greeks from southeastern Ukraine who arrived in mainly Northern Greece as economic migrants
in the 1990s.
</item 45>

<item 46>
Melodifestivalen 1973
Melodifestivalen 1973 was the selection for the 14th song to represent Sweden at the Eurovision Song Contest. It was the 13th time that this system of picking a
song had been used. 10 songwriters were selected by SVT for the competition. The final was broadcast on TV1 but was not broadcast on radio.
</item 46>

<item 47>
100% English
100% English is a Channel 4 television programme shown in November 2006 in the United Kingdom. It looked at the genetic makeup of English people who considered
themselves to be ethnically English and found that while all had an ethnic makeup similar to people of European descent, a minority discovered genetic markers
from North Africa and the Middle East from several generations before they were born. The presenter was Andrew Graham-Dixon. The test results were interpreted
by DNAPrint Genomics, based in Sarasota, Florida, United States.
</item 47>

<item 48>
Denmark Place fire
The Denmark Place fire occurred on 16 August 1980 at 18 Denmark Place in Central London, United Kingdom. The fire, caused by arson, killed 37 people of eight
different nationalities, most of whom were Spanish or Latin American, who were patrons of two unlicensed bars in the building. At the time, "The Sunday Times"
suggested that it could be "the worst mass murder in British history".
</item 48>

<item 49>
Immanu El
Immanu El started as a musical experiment in 2004 by 16-year-old Claes Strängberg, who was soon joined by his twin brother Per and friends David Lillberg,
Jonatan Josefsson. After a few concerts in Sweden, supporting such bands as Logh and Loney, Dear, Immanu El was booked to perform at Rookiefestivalen in
Hultsfred, a festival hosted by Hultsfredsfestivalen (Rockparty) - the biggest Swedish music festival at the time and an opportunity for unsigned bands to
perform at a major event. The band released their first demo EP titled "Killerwhale" in 2005, before they signed with Swedish independent record label And the
Sound Records and Japanese label Thomason Sounds (Inpartmaint) in 2006.
</item 49>

<item 50>
Necessary Records
Necessary Records is a record label based in the UK, founded by Warren Clarke, a former A&R executive at London Records and Edel, in 2003. Clarke describes that
the label was born out of a creative necessity. "It's an outlet for records that should and must be heard. An outlet for artists that deserve to and will, touch
the widest possible audience."
</item 50>

<item 51>
Germany
In 2011, 33% of Germans were not members of officially recognised religious associations with special status. Irreligion in Germany is strongest in the former
East Germany, which used to be predominantly Protestant before state atheism, and major metropolitan areas.A 2017 estimate even shows that 37.0% of the German
population were nonconfessional.Islam is the second largest religion in the country. In the 2011 census, 1.9% of the census population (1.52 million people)
gave their religion as Islam, but this figure is deemed unreliable because a disproportionate number of adherents of this religion (and other religions, such as
Judaism) are likely to have made use of their right not to answer the question. Figures from Religionswissenschaftlicher Medien- und Informationsdienst suggest
a figure of 4.4 to 4.7 million (around 5.5% of the population) in 2015. A study conducted by the Federal Office for Migration and Refugees found that between
2011 and 2015 the Muslim population rose by 1.2 million people, mostly due to immigration.
</item 51>

<item 52>
Kaliningrad
Kaliningrad (Russian: Калининград, IPA: (kəljɪnjɪnˈɡrat); former German name: Königsberg; Yiddish: קעניגסבערג, Kenigsberg; Russian: Кёнигсберг, tr. Kyonigsberg;
Old Prussian: Twangste, Kunnegsgarbs, Knigsberg) is the administrative center of Kaliningrad Oblast, a Russian exclave between Poland and Lithuania on the
Baltic Sea.
</item 52>

<item 53>
Switzerland
In the 2000s, domestic and international institutions expressed concern about what they perceived as an increase in xenophobia, particularly in some political
campaigns. In reply to one critical report the Federal Council noted that "racism unfortunately is present in Switzerland", but stated that the high proportion
of foreign citizens in the country, as well as the generally unproblematic integration of foreigners", underlined Switzerland's openness.
</item 53>

<item 54>
New York City
The city's population in 2010 was 44% white (33.3% non-Hispanic white), 25.5% black (23% non-Hispanic black), 0.7% Native American, and 12.7% Asian. Hispanics
of any race represented 28.6% of the population, while Asians constituted the fastest-growing segment of the city's population between 2000 and 2010; the
non-Hispanic white population declined 3 percent, the smallest recorded decline in decades; and for the first time since the Civil War, the number of blacks
declined over a decade.
</item 54>

<item 55>
Geneva, Nebraska
As of the census of 2000, there were 2,226 people, 957 households, and 618 families residing in the city. The population density was 1,486.5 people per square
mile (573.0/km²). There were 1,050 housing units at an average density of 701.2 per square mile (270.3/km²). The racial makeup of the city was 99.01% White,
0.04% African American, 0.27% Native American, 0.45% from other races, and 0.22% from two or more races. Hispanic or Latino of any race were 0.81% of the
population.
</item 55>

<item 56>
East Prussia
After the expulsion of the German population ethnic Russians, Belarusians, and Ukrainians were settled in the northern part. In the Soviet part of the region, a
policy of eliminating all remnants of German history was pursued. All German place names were replaced by new Russian names. The exclave was a military zone,
which was closed to foreigners; Soviet citizens could only enter with special permission. In 1967 the remnants of Königsberg Castle were demolished on the
orders of Leonid Brezhnev to make way for a new "House of the Soviets".
</item 56>

<item 57>
Nanjing
As in most of eastern China the ethnic makeup of Nanjing is predominantly Han nationality (98.56 percent), with 50 other minority nationalities. In 1999, 77,394
residents belonged to minority nationalities, among which the vast majority (64,832) were Hui nationalities, contributing 83.76 percent to the minority
population. The second and third largest minority groups were Manchu (2,311) and Zhuang (533) nationalities. Most of the minority nationalities resided in
Jianye District, comprising 9.13 percent of the district's population.
</item 57>

<item 58>
Nothing Records
Nothing Records was an American record label specializing in industrial rock and electronic music, founded by John Malm Jr. and Trent Reznor in 1992. It is
considered an example of a vanity label, where an artist is able to run a label with some degree of independence from within a larger parent company, in this
case being Interscope Records.
</item 58>

<item 59>
Mali
Although Mali has enjoyed a reasonably good inter-ethnic relationships based on the long history of coexistence, some hereditary servitude and bondage
relationship exist, as well as ethnic tension between settled Songhai and nomadic Tuaregs of the north. Due to a backlash against the northern population after
independence, Mali is now in a situation where both groups complain about discrimination on the part of the other group. This conflict also plays a role in the
continuing Northern Mali conflict where there is a tension between both Tuaregs and the Malian government, and the Tuaregs and radical Islamists who are trying
to establish sharia law.
</item 59>

<item 60>
Plymouth
58.1% of the population described themselves in the 2011 census return as being at least nominally Christian and 0.8% as Muslim with all other religions
represented by less than 0.5% each. The portion of people without a religion is 32.9%; above the national average of 24.7%. 7.1% did not state their religious
belief. Since the 2001 Census, the number of Christians and Jews has decreased (-16% and -7% respectively), while all other religions have increased and
non-religious people have almost doubled in number.
</item 60>

<item 61>
Myanmar
According to Pew Research, 7% of the population identifies as Christian; 4% as Muslim; 1% follows traditional animistic beliefs; and 2% follow other religions,
including Mahayana Buddhism, Hinduism, and East Asian religions. However, according to a US State Department's 2010 international religious freedom report,
official statistics are alleged to underestimate the non-Buddhist population. Independent researchers put the Muslim population at 6 to 10% of the
population[citation needed]. Jehovah's Witnesses have been present since 1914 and have about 80 congregations around the country and a branch office in Yangon
publishing in 16 languages. A tiny Jewish community in Rangoon had a synagogue but no resident rabbi to conduct services.
</item 61>

<item 62>
Hux Records
Hux Records is a British record label based in England, which was launched in 1998. They specialise in releasing old material, especially in unreleased BBC
recordings such as John Peel Sessions and BBC Radio 1 concerts. Hux has gained a reputation as an excellent independent record label, offering an eclectic
selection of classic archive recordings. Hux has also re-released recordings by such artists as Malcolm Morley's Sam Apple Pie and Help Yourself; and Man's
debut album, which was recorded in 1976 but not released latterly (the master tapes were lost and only discovered recently).
</item 62>

<item 63>
Zhejiang
The rapid development of religions in Zhejiang has driven the local committee of ethnic and religious affairs to enact measures to rationalise them in 2014,
variously named "Three Rectifications and One Demolition" operations or "Special Treatment Work on Illegally Constructed Sites of Religious and Folk Religion
Activities" according to the locality. These regulations have led to cases of demolition of churches and folk religion temples, or the removal of crosses from
churches' roofs and spires. An exemplary case was that of the Sanjiang Church.
</item 63>

<item 64>
Browns Valley, Minnesota
As of the census of 2000, there were 690 people, 285 households, and 171 families residing in the city.  The population density was 878.5 people per square mile
(337.2/km²).  There were 317 housing units at an average density of 403.6 per square mile (154.9/km²).  The racial makeup of the city was 82.61% White, 15.80%
Native American, 0.43% Asian, 0.14% Pacific Islander, 0.14% from other races, and 0.87% from two or more races. Hispanic or Latino of any race were 1.74% of the
population.
</item 64>

<item 65>
Post-punk
During the initial punk era, a variety of entrepreneurs interested in local punk-influenced music scenes began founding independent record labels, including
Rough Trade (founded by record shop owner Geoff Travis) and Factory (founded by Manchester-based television personality Tony Wilson). By 1977, groups began
pointedly pursuing methods of releasing music independently , an idea disseminated in particular by the Buzzcocks' release of their Spiral Scratch EP on their
own label as well as the self-released 1977 singles of Desperate Bicycles. These DIY imperatives would help form the production and distribution infrastructure
of post-punk and the indie music scene that later blossomed in the mid-1980s.
</item 65>

<item 66>
Houston
The racial makeup of the city was 49.3% White, 25.3% African American, 5.3% Asian, 0.7% American Indian, 0.1% Pacific Islander, 16.5% from some other race, and
3.1% from two or more races. In addition, Hispanics made up 37.4% of Houston's population while non-Hispanic whites made up 30.8%, down from 62.4% in 1970.
</item 66>

<item 67>
Ashkenazi Jews
The genome-wide genetic study carried out in 2010 by Behar et al. examined the genetic relationships among all major Jewish groups, including Ashkenazim, as
well as the genetic relationship between these Jewish groups and non-Jewish ethnic populations. The study found that contemporary Jews (excluding Indian and
Ethiopian Jews) have a close genetic relationship with people from the Levant. The authors explained that "the most parsimonious explanation for these
observations is a common genetic origin, which is consistent with an historical formulation of the Jewish people as descending from ancient Hebrew and Israelite
residents of the Levant".
</item 67>

<item 68>
Sony Music
In 2004, SME and Bertelsmann Music Group merged as Sony BMG Music Entertainment. When Sony acquired BMG's half of the conglomerate in 2008, Sony BMG reverted to
the SME name. The buyout led to the dissolution of BMG, which then relaunched as BMG Rights Management. Out of the "Big Three" record companies, with Universal
Music Group being the largest and Warner Music Group, SME is middle-sized.
</item 68>

<item 69>
Burning Heart Records
Burning Heart Records is an independent record label formed in 1993 in Fagersta, Sweden and currently based in Örebro. It has a close affiliation with
Californian label Epitaph Records, who own the rights to distribute Burning Heart's output in North America. It also started a German office in Berlin in the
end of 2003.
</item 69>

<item 70>
New Haven, Connecticut
Previous influxes among ethnic groups have been African-Americans in the postwar era, and Irish, Italian and (to a lesser degree) Slavic peoples in the prewar
period.
</item 70>

<item 71>
Reykjavík
Reykjavík is by far the largest and most populous settlement in Iceland. The municipality of Reykjavík had a population of 128,793 on 1 January 2019; that is
36% of the country's population. The Capital Region, which includes the capital and six municipalities around it, was home to 228,231 people; that is over 63%
of the country's population.On 1 January 2018, of the city's population of 126,041, immigrants of the first and second generation numbered 20,910 (16.6%),
increasing from 12,352 (10.4%) in 2008 and 3,106 (2.9%) in 1998.
</item 71>

<item 72>
Race (human categorization)
Abu el-Haj argues that genomics and the mapping of lineages and clusters liberates "the new racial science from the older one by disentangling ancestry from
culture and capacity."[citation needed] As an example, she refers to recent work by Hammer et al., which aimed to test the claim that present-day Jews are more
closely related to one another than to neighbouring non-Jewish populations. Hammer et al. found that the degree of genetic similarity among Jews shifted
depending on the locus investigated, and suggested that this was the result of natural selection acting on particular loci. They focused on the non-recombining
Y-chromosome to "circumvent some of the complications associated with selection".
</item 72>

<item 73>
Friend, Nebraska
As of the census of 2000, there were 1,174 people, 475 households, and 326 families residing in the city. The population density was 1,473.4 people per square
mile (566.6/km²). There were 516 housing units at an average density of 647.6 per square mile (249.0/km²). The racial makeup of the city was 98.64% White, 0.26%
Native American, 0.34% from other races, and 0.77% from two or more races. Hispanic or Latino of any race were 0.85% of the population.
</item 73>

<item 74>
List of territorial entities where German is an official language
Country Population 2014 / 2015 Speakers Notes (native) (second) Germany 81,083,600 74,430,000 (91.8%) 5,600,000 (6.9%) Sole nationwide official language Belgium
11,245,629 73,000 (0.6%) 2,472,746 (22%) De jure nationwide co-official language (majority language only in German speaking community) Austria 8,602,112
7,999,964 (93%) 516,000 (6%) De jure sole nationwide official language Switzerland 8,256,000 5,329,393 (64.6%) 395,000 (5%) Co-official language at federal
level; de jure sole official language in 17, co-official in 4 cantons (out of 26) Luxembourg 562,958 11,000 (2%) 380,000 (67.5%) De jure nationwide co-official
language Liechtenstein 37,370 32,075 (85.8%) 5,200 (13.
</item 74>

<item 75>
1939 German ultimatum to Lithuania
Klaipėda (German: Memel), an important seaport in East Prussia, was detached from Germany by Article 28 of the Treaty of Versailles and was governed by the
Allies according to Article 99. France assumed administration of the region while Lithuania continued to lobby for its control, claiming that it should belong
to Lithuania as it had a significant Lithuanian population (see Lithuania Minor) and was that country's only access to the Baltic Sea. Poland also laid claim to
the territory. As the Allies were hesitant to make a decision and it seemed that the region would remain a free state much like the Free City of Danzig,
Lithuania took the initiative and organized the Klaipėda Revolt in January 1923. Soviet Russia and Germany supported the action. The region, as an autonomous
territory with its own parliament (Klaipėda Parliament), was attached to Lithuania. The region covered about 2,400 km² and had a population of approximately
140,000.During the 1920s, Lithuania and Germany maintained a relatively normal relationship as they were united by anti-Polish sentiment.
</item 75>

<item 76>
Altoona, Iowa
As of the census of 2000, there were 10,345 people, 3,850 households, and 2,895 families residing in the city. The population density was 1,835.4 people per
square mile (708.2/km²). There were 3,959 housing units at an average density of 557.3 per square mile (215.3/km²). The racial makeup of the city was 97.11%
White, 0.92% African American, 0.33% Native American, 0.46% Asian, 0.41% Pacific Islander, 0.77% from other races, and 1.20% from two or more races. Hispanic or
Latino of any race were 1.65% of the population.
</item 76>

<item 77>
New York City
Throughout its history, the city has been a major port of entry for immigrants into the United States; more than 12 million European immigrants were received at
Ellis Island between 1892 and 1924. The term "melting pot" was first coined to describe densely populated immigrant neighborhoods on the Lower East Side. By
1900, Germans constituted the largest immigrant group, followed by the Irish, Jews, and Italians. In 1940, whites represented 92% of the city's population.
</item 77>

<item 78>
Hamburg Records
Hamburg Records is a Hamburg, Germany based independent record label and artist management owned by Pyogenesis vocalist Flo V. Schwarz.
</item 78>

<item 79>
Detroit
While Blacks/African-Americans comprised only 13 percent of Michigan's population in 2010, they made up nearly 82 percent of Detroit's population. The next
largest population groups were Whites, at 10 percent, and Hispanics, at 6 percent. According to the 2010 Census, segregation in Detroit has decreased in
absolute and in relative terms. In the first decade of the 21st century, about two-thirds of the total black population in metropolitan area resided within the
city limits of Detroit. The number of integrated neighborhoods has increased from 100 in 2000 to 204 in 2010. The city has also moved down the ranking, from
number one most segregated to number four. A 2011 op-ed in The New York Times attributed the decreased segregation rating to the overall exodus from the city,
cautioning that these areas may soon become more segregated. This pattern already happened in the 1970s, when apparent integration was actually a precursor to
white flight and resegregation. Over a 60-year period, white flight occurred in the city.
</item 79>

<item 80>
Ashkenazi Jews
Bray et al. therefore postulate that these results reflect not the population antiquity but a history of mixing between genetically distinct populations in
Europe. However, it's possible that the relaxation of marriage prescription in the ancestors of Ashkenazim that drove their heterozygosity up, while the
maintenance of the FBD rule in native Middle Easterners have been keeping their heterozygosity values in check. Ashkenazim distinctiveness as found in the Bray
et al. study, therefore, may come from their ethnic endogamy (ethnic inbreeding), which allowed them to "mine" their ancestral gene pool in the context of
relative reproductive isolation from European neighbors, and not from clan endogamy (clan inbreeding). Consequently, their higher diversity compared to Middle
Easterners stems from the latter's marriage practices, not necessarily from the former's admixture with Europeans.
</item 80>

<item 81>
Ashkenazi Jews
A 2006 study found Ashkenazi Jews to be a clear, homogeneous genetic subgroup. Strikingly, regardless of the place of origin, Ashkenazi Jews can be grouped in
the same genetic cohort – that is, regardless of whether an Ashkenazi Jew's ancestors came from Poland, Russia, Hungary, Lithuania, or any other place with a
historical Jewish population, they belong to the same ethnic group. The research demonstrates the endogamy of the Jewish population in Europe and lends further
credence to the idea of Ashkenazi Jews as an ethnic group. Moreover, though intermarriage among Jews of Ashkenazi descent has become increasingly common, many
Haredi Jews, particularly members of Hasidic or Hareidi sects, continue to marry exclusively fellow Ashkenazi Jews. This trend keeps Ashkenazi genes prevalent
and also helps researchers further study the genes of Ashkenazi Jews with relative ease. It is noteworthy that these Haredi Jews often have extremely large
families.
</item 81>

<item 82>
Race (human categorization)
Coop et al. (2009) found "a selected allele that strongly differentiates the French from both the Yoruba and Han could be strongly clinal across Europe, or at
high frequency in Europe and absent elsewhere, or follow any other distribution according to the geographic nature of the selective pressure. However, we see
that the global geographic distributions of these putatively selected alleles are largely determined simply by their frequencies in Yoruba, French and Han
(Figure 3). The global distributions fall into three major geographic patterns that we interpret as non-African sweeps, west Eurasian sweeps and East Asian
sweeps, respectively."
</item 82>

<item 83>
Ashkenazi Jews
Atzmon's team found that the SNP markers in genetic segments of 3 million DNA letters or longer were 10 times more likely to be identical among Jews than
non-Jews. Results of the analysis also tally with biblical accounts of the fate of the Jews. The study also found that with respect to non-Jewish European
groups, the population most closely related to Ashkenazi Jews are modern-day Italians. The study speculated that the genetic-similarity between Ashkenazi Jews
and Italians may be due to inter-marriage and conversions in the time of the Roman Empire. It was also found that any two Ashkenazi Jewish participants in the
study shared about as much DNA as fourth or fifth cousins.
</item 83>

<item 84>
Tunes, Norway
Tunes is a village in Bergen municipality, Norway. It is a part of the urban area Indre Arna, which has a population of 6,166.
</item 84>

<item 85>
Asian Man Records
Asian Man Records is a DIY record label run by Mike Park in Monte Sereno, California. Park started a record label and began releasing music in 1989 under the
name Dill Records, with the Asian Man label established May 1996.
</item 85>

<item 86>
The Right Stuff Records
The Right Stuff Records is a reissue record label that was part of EMI, which is now owned by Universal Music Group and is based out of Santa Monica,
California.
</item 86>

<item 87>
Thuringia
In July 2013, there were 41,000 non-Germans by citizenship living in Thuringia (1.9% of the population − among the smallest proportions of any state in
Germany). Nevertheless, the number rose from 33,000 in July 2011, an increase of 24% in only two years. About 4% of the population are migrants (including
persons that already received the German citizenship). The biggest groups of foreigners by citizenship are (as of 2012): Russians (3,100), Poles (3,000),
Vietnamese (2,800), Turks (2,100) and Ukrainians (2,000). The amount of foreigners varies between regions: the college towns Erfurt, Jena, Weimar and Ilmenau
have the highest rates, whereas there are almost no migrants living in the most rural smaller municipalities.
</item 87>

<item 88>
Råslätts IP
Råslätts IP is a sports ground in Råslätt in Jönköping, Sweden. It is mostly used for bandy, soccer and track and field athletics, and serves as home ground for
Jönköping Bandy IF's bandy team and Råslätts SK's soccer team. The artificial ice rink was opened on 15 January 1988. There are plans to build a multi arena
with an indoor bandy venue, originally thought to have been completed by 2009.
</item 88>

<item 89>
Three Gut Records
Three Gut Records was a Guelph, Ontario, Canada based independent record label. It was founded in 1999 by Lisa Moran and Tyler Clarke Burke as a vehicle for
releasing albums by their friends; it became an influential player in Canadian music with the breakout success of the Constantines' self-titled 2001 release on
the label. Three Gut releases were distributed by Outside Music.
</item 89>

<item 90>
New Haven, Connecticut
The U.S. Census Bureau reports a 2010 population of 129,779, with 47,094 households and 25,854 families within the city of New Haven. The population density is
6,859.8 people per square mile (2,648.6/km²). There are 52,941 housing units at an average density of 2,808.5 per square mile (1,084.4/km²). The racial makeup
of the city is 42.6% White, 35.4% African American, 0.5% Native American, 4.6% Asian, 0.1% Pacific Islander, 12.9% from other races, and 3.9% from two or more
races. Hispanic or Latino residents of any race were 27.4% of the population. Non-Hispanic Whites were 31.8% of the population in 2010, down from 69.6% in 1970.
The city's demography is shifting rapidly: New Haven has always been a city of immigrants and currently the Latino population is growing rapidly.
</item 90>

<item 91>
The Little Orchestra Society
The Little Orchestra Society is an American orchestra based at 330 West 42nd Street, 12th Floor, in New York City. It was founded in 1947 by Thomas Scherman,
who served as its conductor until his death in 1979. From 1979 to 2011 the Orchestra was led by Dino Anagnost. Its membership has ranged between 45 and 60
musicians. The orchestra's name is borrowed from The Little Orchestra of London, which was formed by Felix Mendelssohn during the Bach Revival. In 2013, the
Orchestra named James Judd its new Music Director.
</item 91>

<item 92>
Metropolis International
Metropolis International Group Limited, established in 1994, is a predominantly UK-based media and technology group specialising in business, consumer and
travel media including awards, events and websites, business software, and reward and benefit programmes. It currently has 300 employees and runs offices in
West London, Croydon, Bolton, Chester, Dublin, Acton and New York City. The company's headquarters are currently located in Acton, West London.
</item 92>

<item 93>
Steve Loeb
Steve Loeb is an American composer, music producer and the owner of Greene Street Recording which Loeb opened in 1976 at 112 Greene Street in New York's Soho.
The forerunner of synthesizing the genres of heavy metal and hip-hop, Loeb produced chart records for 13 albums for heavy metal icons Riot and the Top 10 pop
single "Amityville" for rapper Lovebug Starski which Loeb wrote with rapper Kurtis Blow.
</item 93>

<item 94>
Houston
According to the 2010 Census, whites made up 51% of Houston's population; 26% of the total population were non-Hispanic whites. Blacks or African Americans made
up 25% of Houston's population. American Indians made up 0.7% of the population. Asians made up 6% (1.7% Vietnamese, 1.3% Chinese, 1.3% Indian, 0.9% Pakistani,
0.4% Filipino, 0.3% Korean, 0.1% Japanese), while Pacific Islanders made up 0.1%. Individuals from some other race made up 15.2% of the city's population, of
which 0.2% were non-Hispanic. Individuals from two or more races made up 3.3% of the city. At the 2000 Census, there were 1,953,631 people and the population
density was 3,371.7 people per square mile (1,301.8/km²).
</item 94>

<item 95>
God's House (film)
The film follows Norman H. Gershman, an American photographer as he travels to Albania, a mostly Muslim country, interviewing and photographing families who
rescued Jews during World War II. Along the way Gershman meets Rexhep Hoxha, a Muslim shopkeeper. Rexhep seeks to fulfill a promise made by his father to the
Jewish family they sheltered during Nazi occupation. With Gershman's help, Rexhep embarks on a journey across cultural and religious divides to return a set of
mysterious books written in Hebrew to the original owners. On his quest, Rexhep discovers the unknown story of his father’s astonishing act of bravery and
selflessness.
</item 95>

<item 96>
Strangers No More
Strangers No More is a 2010 short documentary film about a school in Tel Aviv, Israel, where children from 48 different countries and diverse backgrounds come
together to learn. The parents of these children are among over 300,000 transnational migrant workers who have arrived in Israel—some with government
authorization and others undocumented.
</item 96>

<item 97>
Czech language
The languages have not undergone the deliberate highlighting of minor linguistic differences in the name of nationalism as has occurred in the Bosnian, Serbian
and Croatian standards of Serbo-Croatian. However, most Slavic languages (including Czech) have been distanced in this way from Russian influences because of
widespread public resentment against the former Soviet Union (which occupied Czechoslovakia in 1968). Czech and Slovak form a dialect continuum, with great
similarity between neighboring Czech and Slovak dialects. (See "Dialects" below.)
</item 97>

<item 98>
Sand, Hedmark
Sand is the administrative centre of Nord-Odal municipality, Norway. It is located at between two lakes; Råsen and the northwestern arm of Storsjøen. Its
population (SSB 2012) is 1019.
</item 98>

<item 99>
Winhill/Losehill
Winhill/Losehill is a Swedish six-member musical band from Umeå, Sweden led by vocalist Jonas Svennem Lundberg. The band's name is taken from two mountains
located in the English village of Hope, Derbyshire, namely Win Hill and Lose Hill. It is a tribute to the location where Jonas Svennem Lundberg took part in a
folk music camp at a younger age.
</item 99>

<item 100>
London
London is also home to sizeable Muslim, Hindu, Sikh, and Jewish communities. Notable mosques include the East London Mosque in Tower Hamlets, London Central
Mosque on the edge of Regent's Park and the Baitul Futuh Mosque of the Ahmadiyya Muslim Community. Following the oil boom, increasing numbers of wealthy Hindus
and Middle-Eastern Muslims have based themselves around Mayfair and Knightsbridge in West London. There are large Muslim communities in the eastern boroughs of
Tower Hamlets and Newham. Large Hindu communities are in the north-western boroughs of Harrow and Brent, the latter of which is home to Europe's largest Hindu
temple, Neasden Temple. London is also home to 42 Hindu temples. There are Sikh communities in East and West London, particularly in Southall, home to one of
the largest Sikh populations and the largest Sikh temple outside India.
</item 100>
=== END ITEM id=344f96325747e5f7 ===
