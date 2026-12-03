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

=== ITEM id=26d94edf58665e4e ===
Gold sentences and facts:
Sentence 0: Ashkenazi Jews represent the bulk of modern Jewry, with at least 70% of Jews worldwide (and up to 90% prior to World War II and the Holocaust). As a result of their emigration from Europe, Ashkenazim also represent the overwhelming majority of Jews in the New World continents, in countries such as the United States, Canada, Argentina, Australia, and Brazil. In France, the immigration of Jews from Algeria (Sephardim) has led them to outnumber the Ashkenazim. Only in Israel is the Jewish population representative of all groups, a melting pot independent of each group's proportion within the overall world Jewish population.
  Fact 0.0: Ashkenazi Jews represent the bulk of modern Jewry.
  Fact 0.1: Ashkenazi Jews represent at least 70% of Jews worldwide.
  Fact 0.2: Ashkenazi Jews represented up to 90% of Jews worldwide prior to World War II and the Holocaust.
  Fact 0.3: Ashkenazim represent the overwhelming majority of Jews in the New World continents as a result of their emigration from Europe.
  Fact 0.4: Ashkenazim represent the overwhelming majority of Jews in the United States, Canada, Argentina, Australia, and Brazil.
  Fact 0.5: In France, the immigration of Jews from Algeria (Sephardim) has led them to outnumber the Ashkenazim.
  Fact 0.6: Only in Israel is the Jewish population representative of all groups.
  Fact 0.7: Israel's Jewish population is a melting pot independent of each group's proportion within the overall world Jewish population.
Sentence 1: A 2010 study on Jewish ancestry by Atzmon-Ostrer et al. stated "Two major groups were identified by principal component, phylogenetic, and identity by descent (IBD) analysis: Middle Eastern Jews and European/Syrian Jews. The IBD segment sharing and the proximity of European Jews to each other and to southern European populations suggested similar origins for European Jewry and refuted large-scale genetic contributions of Central and Eastern European and Slavic populations to the formation of Ashkenazi Jewry", as both groups – the Middle Eastern Jews and European/Syrian Jews – shared common ancestors in the Middle East about 2500 years ago. The study examines genetic markers spread across the entire genome and shows that the Jewish groups (Ashkenazi and non Ashkenazi) share large swaths of DNA, indicating close relationships and that each of the Jewish groups in the study (Iranian, Iraqi, Syrian, Italian, Turkish, Greek and Ashkenazi) has its own genetic signature but is more closely related to the other Jewish groups than to their fellow non-Jewish countrymen. Atzmon's team found that the SNP markers in genetic segments of 3 million DNA letters or longer were 10 times more likely to be identical among Jews than non-Jews. Results of the analysis also tally with biblical accounts of the fate of the Jews. The study also found that with respect to non-Jewish European groups, the population most closely related to Ashkenazi Jews are modern-day Italians. The study speculated that the genetic-similarity between Ashkenazi Jews and Italians may be due to inter-marriage and conversions in the time of the Roman Empire. It was also found that any two Ashkenazi Jewish participants in the study shared about as much DNA as fourth or fifth cousins.
  Fact 1.0: A 2010 study on Jewish ancestry by Atzmon-Ostrer et al. stated that two major groups were identified by principal component, phylogenetic, and identity by descent (IBD) analysis: Middle Eastern Jews and European/Syrian Jews.
  Fact 1.1: The study stated that the IBD segment sharing and the proximity of European Jews to each other and to southern European populations suggested similar origins for European Jewry.
  Fact 1.2: The study stated that the IBD analysis refuted large-scale genetic contributions of Central and Eastern European and Slavic populations to the formation of Ashkenazi Jewry.
  Fact 1.3: The study stated that Middle Eastern Jews and European/Syrian Jews shared common ancestors in the Middle East about 2500 years ago.
  Fact 1.4: The study examines genetic markers spread across the entire genome.
  Fact 1.5: The study shows that the Jewish groups (Ashkenazi and non-Ashkenazi) share large swaths of DNA, indicating close relationships.
  Fact 1.6: Each of the Jewish groups in the study (Iranian, Iraqi, Syrian, Italian, Turkish, Greek and Ashkenazi) has its own genetic signature.
  Fact 1.7: Each of the Jewish groups in the study is more closely related to the other Jewish groups than to its fellow non-Jewish countrymen.
  Fact 1.8: The study found that SNP markers in genetic segments of 3 million DNA letters or longer were 10 times more likely to be identical among Jews than non-Jews.
  Fact 1.9: Results of the analysis tally with biblical accounts of the fate of the Jews.
  Fact 1.10: With respect to non-Jewish European groups, the population most closely related to Ashkenazi Jews is modern-day Italians.
  Fact 1.11: The study speculated that the genetic similarity between Ashkenazi Jews and Italians may be due to inter-marriage and conversions in the time of the Roman Empire.
  Fact 1.12: Any two Ashkenazi Jewish participants in the study shared about as much DNA as fourth or fifth cousins.

Retrieved items:
<item 1>
Religion in the United States
The Catholic Church, 68,202,492 members The Southern Baptist Convention, 16,136,044 members The United Methodist Church, 7,679,850 members The Church of Jesus
Christ of Latter - day Saints, 6,157,238 members The Church of God in Christ, 5,499,875 members
</item 1>

<item 2>
West Coast of the United States
As of the 2010 Census, the estimated population of the Census Bureau's Pacific Region was approximately 47.8 million (56.9 million if Nevada and Arizona are
included) -- about 15.3% (18.2% with Nevada and Arizona) of US population. The largest city on the west coast of the United States is Los Angeles.
</item 2>

<item 3>
Demographics of New Zealand
Demographics of New Zealand Population pyramid taken from the 2013 census Population 4,793,700 Density 17.9 / km (46.4 / sq mi) Growth rate 2.1% Birth rate
12.65 per 1000 pop. Death rate 6.64 per 1000 pop. Life expectancy male 79.9 years female 83.4 years Fertility rate 1.87 births per woman Infant mortality rate
3.58 per 1000 live births Net migration rate 14.72 per 1000 pop.
</item 3>

<item 4>
Israel
Israel (/ˈɪzreɪəl/ or /ˈɪzriːəl/; Hebrew: יִשְׂרָאֵל‎ Yisrā'el; Arabic: إِسْرَائِيل‎ Isrāʼīl), officially the State of Israel (Hebrew: מְדִינַת יִשְׂרָאֵל‎
Medīnat Yisrā'el [mediˈnat jisʁaˈʔel] ( listen); Arabic: دولة إِسْرَائِيل‎ Dawlat Isrāʼīl [dawlat ʔisraːˈʔiːl]), is a sovereign state in Western Asia. The
country is situated in the Middle East at the southeastern shore of the Mediterranean Sea and the northern shore of the Gulf of Aqaba in the Red Sea.
</item 4>

<item 5>
Eritrea
According to recent estimates, 50% of the population adheres to Christianity, Islam 48%, while 2% of the population follows other religions including
traditional African religion and animism. According to a study made by Pew Research Center, 63% adheres to Christianity and 36% adheres to Islam. Since May
2002, the government of Eritrea has officially recognized the Eritrean Orthodox Tewahedo Church (Oriental Orthodox), Sunni Islam, the Eritrean Catholic Church
(a Metropolitanate sui juris) and the Evangelical Lutheran church. All other faiths and denominations are required to undergo a registration process. Among
other things, the government's registration system requires religious groups to submit personal information on their membership to be allowed to worship.
</item 5>

<item 6>
Jews
Ashkenazi Jews represent the bulk of modern Jewry, with at least 70% of Jews worldwide (and up to 90% prior to World War II and the Holocaust). As a result of
their emigration from Europe, Ashkenazim also represent the overwhelming majority of Jews in the New World continents, in countries such as the United States,
Canada, Argentina, Australia, and Brazil. In France, the immigration of Jews from Algeria (Sephardim) has led them to outnumber the Ashkenazim. Only in Israel
is the Jewish population representative of all groups, a melting pot independent of each group's proportion within the overall world Jewish population.
</item 6>

<item 7>
Greece
Near the northern Greek borders there are also some Slavic–speaking groups, locally known as Slavomacedonian-speaking, most of whose members identify ethnically
as Greeks. Their dialects can be linguistically classified as forms of either Macedonian Slavic or Bulgarian. It is estimated that after the population
exchanges of 1923, Macedonia had 200,000 to 400,000 Slavic speakers. The Jewish community in Greece traditionally spoke Ladino (Judeo-Spanish), today maintained
only by a few thousand speakers. Other notable minority languages include Armenian, Georgian, and the Greco-Turkic dialect spoken by the Urums, a community of
Caucasus Greeks from the Tsalka region of central Georgia and ethnic Greeks from southeastern Ukraine who arrived in mainly Northern Greece as economic migrants
in the 1990s.
</item 7>

<item 8>
Dog
The global dog population is estimated at 525 million:225 based on a transparent methodology, as opposed to other estimates where the methodology has not been
made available – all dog population estimates are based on regional human population densities and land uses.
</item 8>

<item 9>
List of states and territories of the United States by population
As of April 1, 2010, the date of the 2010 United States Census, the nine most populous U.S. states contain slightly more than half of the total population. The
25 least populous states contain less than one - sixth of the total population. California, the most populous state, contains more people than the 21 least
populous states combined.
</item 9>

<item 10>
New Haven, Connecticut
The U.S. Census Bureau reports a 2010 population of 129,779, with 47,094 households and 25,854 families within the city of New Haven. The population density is
6,859.8 people per square mile (2,648.6/km²). There are 52,941 housing units at an average density of 2,808.5 per square mile (1,084.4/km²). The racial makeup
of the city is 42.6% White, 35.4% African American, 0.5% Native American, 4.6% Asian, 0.1% Pacific Islander, 12.9% from other races, and 3.9% from two or more
races. Hispanic or Latino residents of any race were 27.4% of the population. Non-Hispanic Whites were 31.8% of the population in 2010, down from 69.6% in 1970.
The city's demography is shifting rapidly: New Haven has always been a city of immigrants and currently the Latino population is growing rapidly.
</item 10>

<item 11>
Plymouth
58.1% of the population described themselves in the 2011 census return as being at least nominally Christian and 0.8% as Muslim with all other religions
represented by less than 0.5% each. The portion of people without a religion is 32.9%; above the national average of 24.7%. 7.1% did not state their religious
belief. Since the 2001 Census, the number of Christians and Jews has decreased (-16% and -7% respectively), while all other religions have increased and
non-religious people have almost doubled in number.
</item 11>

<item 12>
Germans
By the Middle Ages, large numbers of Jews lived in the Holy Roman Empire and had assimilated into German culture, including many Jews who had previously
assimilated into French culture and had spoken a mixed Judeo-French language. Upon assimilating into German culture, the Jewish German peoples incorporated
major parts of the German language and elements of other European languages into a mixed language known as Yiddish. However tolerance and assimilation of Jews
in German society suddenly ended during the Crusades with many Jews being forcefully expelled from Germany and Western Yiddish disappeared as a language in
Germany over the centuries, with German Jewish people fully adopting the German language.
</item 12>

<item 13>
Jews
Y DNA studies tend to imply a small number of founders in an old population whose members parted and followed different migration paths. In most Jewish
populations, these male line ancestors appear to have been mainly Middle Eastern. For example, Ashkenazi Jews share more common paternal lineages with other
Jewish and Middle Eastern groups than with non-Jewish populations in areas where Jews lived in Eastern Europe, Germany and the French Rhine Valley. This is
consistent with Jewish traditions in placing most Jewish paternal origins in the region of the Middle East. Conversely, the maternal lineages of Jewish
populations, studied by looking at mitochondrial DNA, are generally more heterogeneous. Scholars such as Harry Ostrer and Raphael Falk believe this indicates
that many Jewish males found new mates from European and other communities in the places where they migrated in the diaspora after fleeing ancient Israel. In
contrast, Behar has found evidence that about 40% of Ashkenazi Jews originate maternally from just four female founders, who were of Middle Eastern origin. The
populations of Sephardi and Mizrahi Jewish communities "showed no evidence for a narrow founder effect." Subsequent studies carried out by Feder et al.
</item 13>

<item 14>
Zhejiang
The predominant religions in Zhejiang are Chinese folk religions, Taoist traditions and Chinese Buddhism. According to surveys conducted in 2007 and 2009,
23.02% of the population believes and is involved in cults of ancestors, while 2.62% of the population identifies as Christian, decreasing from 3.92% in 2004.
The reports didn't give figures for other types of religion; 74.36% of the population may be either irreligious or involved in worship of nature deities,
Buddhism, Confucianism, Taoism, folk religious sects, and small minorities of Muslims.
</item 14>

<item 15>
Tunisia
Numerous civilizations and peoples have invaded, migrated to, or have been assimilated into the population over the millennia, with influences of population
from Phoenicians/Carthaginians, Romans, Vandals, Arabs, Spaniards, Ottoman Turks and Janissaries, and French. There was a continuing inflow of nomadic Arab
tribes from Arabia.After the Reconquista and expulsion of non-Christians and Moriscos from Spain, many Spanish Muslims and Jews also arrived. According to
Matthew Carr, "As many as eighty thousand Moriscos settled in Tunisia, most of them in and around the capital, Tunis, which still contains a quarter known as
Zuqaq al-Andalus, or Andalusia Alley."
</item 15>

<item 16>
Egypt
Ethnic Egyptians are by far the largest ethnic group in the country, constituting 91% of the total population. Ethnic minorities include the Abazas, Turks,
Greeks, Bedouin Arab tribes living in the eastern deserts and the Sinai Peninsula, the Berber-speaking Siwis (Amazigh) of the Siwa Oasis, and the Nubian
communities clustered along the Nile. There are also tribal Beja communities concentrated in the south-eastern-most corner of the country, and a number of Dom
clans mostly in the Nile Delta and Faiyum who are progressively becoming assimilated as urbanisation increases.
</item 16>

<item 17>
Slavs
Pomors are distinguished by the presence of Y Haplogroup N among them. Postulated to originate from southeast Asia, it is found at high rates in Uralic peoples.
Its presence in Pomors (called "Northern Russians" in the report) attests to the non-Slavic tribes (mixing with Finnic tribes of northern Eurasia). Autosomally,
Russians are generally similar to populations in central-eastern Europe but some northern Russians are intermediate to Finno-Ugric groups.
</item 17>

<item 18>
Germany
In 2011, 33% of Germans were not members of officially recognised religious associations with special status. Irreligion in Germany is strongest in the former
East Germany, which used to be predominantly Protestant before state atheism, and major metropolitan areas.A 2017 estimate even shows that 37.0% of the German
population were nonconfessional.Islam is the second largest religion in the country. In the 2011 census, 1.9% of the census population (1.52 million people)
gave their religion as Islam, but this figure is deemed unreliable because a disproportionate number of adherents of this religion (and other religions, such as
Judaism) are likely to have made use of their right not to answer the question. Figures from Religionswissenschaftlicher Medien- und Informationsdienst suggest
a figure of 4.4 to 4.7 million (around 5.5% of the population) in 2015. A study conducted by the Federal Office for Migration and Refugees found that between
2011 and 2015 the Muslim population rose by 1.2 million people, mostly due to immigration.
</item 18>

<item 19>
Demographics of New Zealand
In June 2016, New Zealand has an estimated population of 4,693,000, up from the 4,027,947 recorded in the 2006 census. The median child birthing age was 30 and
the total fertility rate is 2.1 births per woman in 2010. In Māori populations the median age is 26 and fertility rate 2.8. In 2010 the age - standardised
mortality rate was 3.8 deaths per 1000 (down from 4.8 in 2000) and the infant mortality rate for the total population was 5.1 deaths per 1000 live births. The
life expectancy of a New Zealand child born in 2014 - 16 was 83.4 years for females, and 79.9 years for males. Life expectancy at birth is forecast to increase
from 80 years to 85 years in 2050 and infant mortality is expected to decline.
</item 19>

<item 20>
Christian
The identification of Jesus as the Messiah is not accepted by Judaism. The term for a Christian in Hebrew is נוּצְרי (Notzri—"Nazarene"), a Talmudic term
originally derived from the fact that Jesus came from the Galilean village of Nazareth, today in northern Israel. Adherents of Messianic Judaism are referred to
in modern Hebrew as יְהוּדִים מָשִׁיחַיים (Yehudim Meshihi'im—"Messianic Jews").
</item 20>

<item 21>
Ashkenazi Jews
Before 2006, geneticists had largely attributed the ethnogenesis of most of the world's Jewish populations, including Ashkenazi Jews, to Israelite Jewish male
migrants from the Middle East and "the women from each local population whom they took as wives and converted to Judaism." Thus, in 2002, in line with this
model of origin, David Goldstein, now of Duke University, reported that unlike male Ashkenazi lineages, the female lineages in Ashkenazi Jewish communities "did
not seem to be Middle Eastern", and that each community had its own genetic pattern and even that "in some cases the mitochondrial DNA was closely related to
that of the host community." In his view this suggested "that Jewish men had arrived from the Middle East, taken wives from the host population and converted
them to Judaism, after which there was no further intermarriage with non-Jews."
</item 21>

<item 22>
Ashkenazi Jews
Historical records show evidence of Jewish communities north of the Alps and Pyrenees as early as the 8th and 9th century. By the 11th century Jewish settlers,
moving from southern European and Middle Eastern centers, appear to have begun to settle in the north, especially along the Rhine, often in response to new
economic opportunities and at the invitation of local Christian rulers. Thus Baldwin V, Count of Flanders, invited Jacob ben Yekutiel and his fellow Jews to
settle in his lands; and soon after the Norman Conquest of England, William the Conqueror likewise extended a welcome to continental Jews to take up residence
there. Bishop Rüdiger Huzmann called on the Jews of Mainz to relocate to Speyer. In all of these decisions, the idea that Jews had the know-how and capacity to
jump-start the economy, improve revenues, and enlarge trade seems to have played a prominent role. Typically Jews relocated close to the markets and churches in
town centres, where, though they came under the authority of both royal and ecclesiastical powers, they were accorded administrative autonomy.
</item 22>

<item 23>
Ashkenazi Jews
A 2001 study by Nebel et al. showed that both Ashkenazi and Sephardic Jewish populations share the same overall paternal Near Eastern ancestries. In comparison
with data available from other relevant populations in the region, Jews were found to be more closely related to groups in the north of the Fertile Crescent.
The authors also report on Eu 19 (R1a) chromosomes, which are very frequent in Central and Eastern Europeans (54%–60%) at elevated frequency (12.7%) in
Ashkenazi Jews. They hypothesized that the differences among Ashkenazim Jews could reflect low-level gene flow from surrounding European populations and/or
genetic drift during isolation. A later 2005 study by Nebel et al., found a similar level of 11.5% of male Ashkenazim belonging to R1a1a (M17+), the dominant
Y-chromosome haplogroup in Central and Eastern Europeans.
</item 23>

<item 24>
Ashkenazi Jews
The genome-wide genetic study carried out in 2010 by Behar et al. examined the genetic relationships among all major Jewish groups, including Ashkenazim, as
well as the genetic relationship between these Jewish groups and non-Jewish ethnic populations. The study found that contemporary Jews (excluding Indian and
Ethiopian Jews) have a close genetic relationship with people from the Levant. The authors explained that "the most parsimonious explanation for these
observations is a common genetic origin, which is consistent with an historical formulation of the Jewish people as descending from ancient Hebrew and Israelite
residents of the Levant".
</item 24>

<item 25>
Culture of India
According to the 2011 census, 79.8% of the population of India practice Hinduism. Islam (14.2%), Christianity (2.3%), Sikhism (1.7%), Buddhism (0.7%) and
Jainism (0.4%) are the other major religions followed by the people of India. Many tribal religions, such as Sarnaism, are found in India, though these have
been affected by major religions such as Hinduism, Buddhism, Islam and Christianity. Jainism, Zoroastrianism, Judaism, and the Bahá'í Faith are also influential
but their numbers are smaller. Atheism and agnostics also have visible influence in India, along with a self-ascribed tolerance to other faiths. According to a
study conducted by the Pew Research Centre, India will have world's largest populations of Hindus and Muslims by 2050. India is expected to have about 311
million Muslims making up around 19–20% of the population and yet about 1.3 billion Hindus are projected to live in India comprising around 76% of the
population.
</item 25>

<item 26>
Ashkenazi Jews
In an ethnic sense, an Ashkenazi Jew is one whose ancestry can be traced to the Jews who settled in Central Europe. For roughly a thousand years, the Ashkenazim
were a reproductively isolated population in Europe, despite living in many countries, with little inflow or outflow from migration, conversion, or
intermarriage with other groups, including other Jews. Human geneticists have argued that genetic variations have been identified that show high frequencies
among Ashkenazi Jews, but not in the general European population, be they for patrilineal markers (Y-chromosome haplotypes) and for matrilineal markers
(mitotypes). However, a 2013 study of Ashkenazi mitochondrial DNA, from the University of Huddersfield in England, suggests that at least 80 percent of the
Ashkenazi maternal lineages derive from the assimilation of mtDNAs indigenous to Europe, probably as a consequence of conversion. Since the middle of the 20th
century, many Ashkenazi Jews have intermarried, both with members of other Jewish communities and with people of other nations and faiths.
</item 26>

<item 27>
Israel
The population of Israel was estimated in 2017 to be 8,777,580 people, of whom 74.7% were Jewish, 20.8% Arab and 4.5% others.
</item 27>

<item 28>
Ashkenazi Jews
Atzmon's team found that the SNP markers in genetic segments of 3 million DNA letters or longer were 10 times more likely to be identical among Jews than
non-Jews. Results of the analysis also tally with biblical accounts of the fate of the Jews. The study also found that with respect to non-Jewish European
groups, the population most closely related to Ashkenazi Jews are modern-day Italians. The study speculated that the genetic-similarity between Ashkenazi Jews
and Italians may be due to inter-marriage and conversions in the time of the Roman Empire. It was also found that any two Ashkenazi Jewish participants in the
study shared about as much DNA as fourth or fifth cousins.
</item 28>

<item 29>
Christian
As of the early 21st century, Christianity has approximately 2.4 billion adherents. The faith represents about a third of the world's population and is the
largest religion in the world. Christians have composed about 33 percent of the world's population for around 100 years. The largest Christian denomination is
the Roman Catholic Church, with 1.17 billion adherents, representing half of all Christians.
</item 29>

<item 30>
Jehovah's Witnesses
As of August 2015, Jehovah's Witnesses report an average of 8.2 million publishers—the term they use for members actively involved in preaching—in 118,016
congregations. In 2015, these reports indicated over 1.93 billion hours spent in preaching and "Bible study" activity. Since the mid-1990s, the number of peak
publishers has increased from 4.5 million to 8.2 million. In the same year, they conducted "Bible studies" with over 9.7 million individuals, including those
conducted by Witness parents with their children. Jehovah's Witnesses estimate their current worldwide growth rate to be 1.5% per year.
</item 30>

<item 31>
Islam by country
About 15% of Muslims reside in Sub-Saharan Africa, and sizeable Muslim communities are also found in the Americas, China, Russia, and Europe.Western Europe
hosts many Muslim immigrant communities where Islam is the second-largest religion after Christianity, where it represents 6% of the total population or 24
million people. Converts and immigrant communities are found in almost every part of the world.
</item 31>

<item 32>
Houston
According to the 2010 Census, whites made up 51% of Houston's population; 26% of the total population were non-Hispanic whites. Blacks or African Americans made
up 25% of Houston's population. American Indians made up 0.7% of the population. Asians made up 6% (1.7% Vietnamese, 1.3% Chinese, 1.3% Indian, 0.9% Pakistani,
0.4% Filipino, 0.3% Korean, 0.1% Japanese), while Pacific Islanders made up 0.1%. Individuals from some other race made up 15.2% of the city's population, of
which 0.2% were non-Hispanic. Individuals from two or more races made up 3.3% of the city. At the 2000 Census, there were 1,953,631 people and the population
density was 3,371.7 people per square mile (1,301.8/km²).
</item 32>

<item 33>
Israel
After World War II, Britain found itself in intense conflict with the Jewish community over Jewish immigration limits, as well as continued conflict with the
Arab community over limit levels. The Haganah joined Irgun and Lehi in an armed struggle against British rule. At the same time, hundreds of thousands of Jewish
Holocaust survivors and refugees sought a new life far from their destroyed communities in Europe. The Yishuv attempted to bring these refugees to Palestine but
many were turned away or rounded up and placed in detention camps in Atlit and Cyprus by the British. Escalating violence culminated with the 1946 King David
Hotel bombing which Bruce Hoffman characterized as one of the "most lethal terrorist incidents of the twentieth century". In 1947, the British government
announced it would withdraw from Mandatory Palestine, stating it was unable to arrive at a solution acceptable to both Arabs and Jews.
</item 33>

<item 34>
Ashkenazi Jews
Bray et al. therefore postulate that these results reflect not the population antiquity but a history of mixing between genetically distinct populations in
Europe. However, it's possible that the relaxation of marriage prescription in the ancestors of Ashkenazim that drove their heterozygosity up, while the
maintenance of the FBD rule in native Middle Easterners have been keeping their heterozygosity values in check. Ashkenazim distinctiveness as found in the Bray
et al. study, therefore, may come from their ethnic endogamy (ethnic inbreeding), which allowed them to "mine" their ancestral gene pool in the context of
relative reproductive isolation from European neighbors, and not from clan endogamy (clan inbreeding). Consequently, their higher diversity compared to Middle
Easterners stems from the latter's marriage practices, not necessarily from the former's admixture with Europeans.
</item 34>

<item 35>
Israel
Israel has two official languages, Hebrew and Arabic. Hebrew is the primary language of the state and is spoken everyday by the majority of the population, and
Arabic is spoken by the Arab minority and Hebrew is taught in Arab schools. English was an official language during the Mandate period; it lost this status
after the creation of Israel, but retains a role comparable to that of an official language, as may be seen in road signs and official documents. Many Israelis
communicate reasonably well in English, as many television programs are broadcast in English with subtitles and the language is taught from the early grades in
elementary school. In addition, Israeli universities offer courses in the English language on various subjects. As a country of immigrants, many languages can
be heard on the streets. Due to mass immigration from the former Soviet Union and Ethiopia (some 130,000 Ethiopian Jews live in Israel), Russian and Amharic are
widely spoken. More than one million Russian-speaking immigrants arrived in Israel from the former Soviet Union states between 1990 and 2004. French is spoken
by around 700,000 Israelis, mostly originating from France and North Africa (see Maghrebi Jews).
</item 35>

<item 36>
New Zealand
Christianity is the predominant religion in New Zealand, although its society is among the most secular in the world. In the 2013 census, 55.0% of the
population identified with one or more religions, including 49.0% identifying as Christians. Another 41.9% indicated that they had no religion. The main
Christian denominations are, by number of adherents, Roman Catholicism (12.6%), Anglicanism (11.8%), Presbyterianism (8.5%) and "Christian not further defined"
(i.e. people identifying as Christian but not stating the denomination, 5.5%). The Māori-based Ringatū and Rātana religions (1.4%) are also Christian in origin.
Immigration and demographic change in recent decades has contributed to the growth of minority religions, such as Hinduism (2.1%), Buddhism (1.5%), Islam (1.2%)
and Sikhism (0.5%). The Auckland Region exhibited the greatest religious diversity.
</item 36>

<item 37>
Africa
Africans profess a wide variety of religious beliefs, and statistics on religious affiliation are difficult to come by since they are often a sensitive topic
for governments with mixed religious populations. According to the World Book Encyclopedia, Islam is the largest religion in Africa, followed by Christianity.
According to Encyclopædia Britannica, 45% of the population are Christians, 40% are Muslims, and 10% follow traditional religions. A small number of Africans
are Hindu, Buddhist, Confucianist, Baha'i, or Jewish. There is also a minority of people in Africa who are irreligious.
</item 37>

<item 38>
New York City
In 2014, the city had an estimated population density of 27,858 people per square mile (10,756/km²), rendering it the most densely populated of all
municipalities housing over 100,000 residents in the United States; however, several small cities (of fewer than 100,000) in adjacent Hudson County, New Jersey
are more dense overall, as per the 2000 Census. Geographically co-extensive with New York County, the borough of Manhattan's population density of 71,672 people
per square mile (27,673/km²) makes it the highest of any county in the United States and higher than the density of any individual American city.
</item 38>

<item 39>
Ashkenazi Jews
A 2010 study by Bray et al., using SNP microarray techniques and linkage analysis found that when assuming Druze and Palestinian Arab populations to represent
the reference to world Jewry ancestor genome, between 35 to 55 percent of the modern Ashkenazi genome can possibly be of European origin, and that European
"admixture is considerably higher than previous estimates by studies that used the Y chromosome" with this reference point. Assuming this reference point the
linkage disequilibrium in the Ashkenazi Jewish population was interpreted as "matches signs of interbreeding or 'admixture' between Middle Eastern and European
populations". On the Bray et al. tree, Ashkenazi Jews were found to be a genetically more divergent population than Russians, Orcadians, French, Basques,
Italians, Sardinians and Tuscans. The study also observed that Ashkenazim are more diverse than their Middle Eastern relatives, which was counterintuitive
because Ashkenazim are supposed to be a subset, not a superset, of their assumed geographical source population. Bray et al.
</item 39>

<item 40>
World population
In demographics, the world population is the total number of humans currently living. The world population was estimated to have reached 7.6 billion as of
October 2017. The United Nations estimates it will further increase to 11.2 billion by the year 2100.
</item 40>

<item 41>
World population
In demographics, the world population is the total number of humans currently living. The world population was estimated to have reached 7.6 billion as of
December 2017. The United Nations estimates it will further increase to 11.8 billion by the year 2100.
</item 41>

<item 42>
Tunisia
That said, an important number of genetic and other historical studies point out to the predominance of the Amazighs in Tunisia. An Ottoman influence has been
particularly significant in forming the Turco-Tunisian community. Other peoples have also migrated to Tunisia during different periods of time, including West
Africans, Greeks, Romans, Phoenicians (Punics), Jews, and French settlers. By 1870 the distinction between the Arabic-speaking mass and the Turkish elite had
blurred.From the late 19th century to after World War II, Tunisia was home to large populations of French and Italians (255,000 Europeans in 1956), although
nearly all of them, along with the Jewish population, left after Tunisia became independent. The history of the Jews in Tunisia goes back some 2,000 years. In
1948 the Jewish population was an estimated 105,000, but by 2013 only about 900 remained.The first people known to history in what is now Tunisia were the
Berbers.
</item 42>

<item 43>
Demographics of Pakistan
Pakistan's estimated population as of August 25, 2017 was 207.77 million people, making it the world's fifth-most - populous country, just behind Indonesia and
slightly ahead of Brazil. During 1950 -- 2011, Pakistan's urban population expanded over sevenfold, while the total population increased by over fourfold. In
the past, the country's population had a relatively high growth rate that has been changed by moderate birth rates. Between 1998 - 2017, the average population
growth rate stood at 2.40%.
</item 43>

<item 44>
Detroit
While Blacks/African-Americans comprised only 13 percent of Michigan's population in 2010, they made up nearly 82 percent of Detroit's population. The next
largest population groups were Whites, at 10 percent, and Hispanics, at 6 percent. According to the 2010 Census, segregation in Detroit has decreased in
absolute and in relative terms. In the first decade of the 21st century, about two-thirds of the total black population in metropolitan area resided within the
city limits of Detroit. The number of integrated neighborhoods has increased from 100 in 2000 to 204 in 2010. The city has also moved down the ranking, from
number one most segregated to number four. A 2011 op-ed in The New York Times attributed the decreased segregation rating to the overall exodus from the city,
cautioning that these areas may soon become more segregated. This pattern already happened in the 1970s, when apparent integration was actually a precursor to
white flight and resegregation. Over a 60-year period, white flight occurred in the city.
</item 44>

<item 45>
Ashkenazi Jews
It is estimated that in the 11th century Ashkenazi Jews composed only three percent of the world's Jewish population, while at their peak in 1931 they accounted
for 92 percent of the world's Jews. Immediately prior to the Holocaust, the number of Jews in the world stood at approximately 16.7 million. Statistical figures
vary for the contemporary demography of Ashkenazi Jews, oscillating between 10 million and 11.2 million. Sergio DellaPergola in a rough calculation of Sephardic
and Mizrahi Jews, implies that Ashkenazi make up less than 74% of Jews worldwide. Other estimates place Ashkenazi Jews as making up about 75% of Jews worldwide.
</item 45>

<item 46>
Buddhism by country
Buddhism is a religion practiced by an estimated 488 million in the world, 495 million, or 535 million people as of the 2010s, representing 9% to 10% of the
world's total population.
</item 46>

<item 47>
Orthodox Judaism
Although sizable Orthodox Jewish communities are located throughout the United States, many American Orthodox Jews live in New York State, particularly in the
New York City Metropolitan Area. Two of the main Orthodox communities in the United States are located in New York City and Rockland County. In New York City,
the neighborhoods of Borough Park, Midwood, Williamsburg, and Crown Heights, located in the borough of Brooklyn, have particularly large Orthodox communities.
The most rapidly growing community of American Orthodox Jews is located in Rockland County and the Hudson Valley of New York, including the communities of
Monsey, Monroe, New Square, and Kiryas Joel. There are also sizable and rapidly growing Orthodox communities throughout New Jersey, particularly in Lakewood,
Teaneck, Englewood, Passaic, and Fair Lawn.
</item 47>

<item 48>
Egypt
Egypt also hosts an unknown number of refugees and asylum seekers, estimated to be between 500,000 and 3 million. There are some 70,000 Palestinian refugees,
and about 150,000 recently arrived Iraqi refugees, but the number of the largest group, the Sudanese, is contested.[nb 1] The once-vibrant and ancient Greek and
Jewish communities in Egypt have almost disappeared, with only a small number remaining in the country, but many Egyptian Jews visit on religious or other
occasions and tourism. Several important Jewish archaeological and historical sites are found in Cairo, Alexandria and other cities.
</item 48>

<item 49>
Ashkenazi Jews
A 2013 trans-genome study carried out by 30 geneticists, from 13 universities and academies, from 9 countries, assembling the largest data set available to
date, for assessment of Ashkenazi Jewish genetic origins found no evidence of Khazar origin among Ashkenazi Jews. "Thus, analysis of Ashkenazi Jews together
with a large sample from the region of the Khazar Khaganate corroborates the earlier results that Ashkenazi Jews derive their ancestry primarily from
populations of the Middle East and Europe, that they possess considerable shared ancestry with other Jewish populations, and that there is no indication of a
significant genetic contribution either from within or from north of the Caucasus region", the authors concluded.
</item 49>

<item 50>
Black Death
The most widely accepted estimate for the Middle East, including Iraq, Iran and Syria, during this time, is for a death rate of about a third. The Black Death
killed about 40% of Egypt's population. Half of Paris's population of 100,000 people died. In Italy, the population of Florence was reduced from 110–120
thousand inhabitants in 1338 down to 50 thousand in 1351. At least 60% of the population of Hamburg and Bremen perished, and a similar percentage of Londoners
may have died from the disease as well. Interestingly while contemporary reports account of mass burial pits being created in response to the large numbers of
dead, recent scientific investigations of a burial pit in Central London found well-preserved individuals to be buried in isolated, evenly spaced graves,
suggesting at least some pre-planning and Christian burials at this time. Before 1350, there were about 170,000 settlements in Germany, and this was reduced by
nearly 40,000 by 1450.
</item 50>

<item 51>
Muslim world
More than 20% of the world's population is Muslim. Current estimates conclude that the number of Muslims in the world is around 1,5 billion. Muslims are the
majority in 49 countries, they speak hundreds of languages and come from diverse ethnic backgrounds. Major languages spoken by Muslims include Arabic, Urdu,
Bengali, Punjabi, Malay, Javanese, Sundanese, Swahili, Hausa, Fula, Berber, Tuareg, Somali, Albanian, Bosnian, Russian, Turkish, Azeri, Kazakh, Uzbek, Tatar,
Persian, Kurdish, Pashto, Balochi, Sindhi and Kashmiri, among many others.
</item 51>

<item 52>
New Zealand
New Zealand's fertility rate of 2.1 is relatively high for a developed country, and natural births account for a significant proportion of population growth.
Consequently, the country has a young population compared to most industrialised nations, with 20% of New Zealanders being 14 years old or younger. By 2050 the
median age is projected to rise from 36 years to 43 years and the percentage of people 60 years of age and older to rise from 18% to 29%. In 2008, the leading
cause of premature death was cancer, at 29.8%, followed by ischaemic heart disease, 19.7%, and then cerebrovascular disease, 9.2%. As of 2016, total expenditure
on health care (including private sector spending) is 9.2% of GDP.
</item 52>

<item 53>
Christian
According to a 2011 Pew Research Center survey, there were 2.2 billion Christians around the world in 2010, up from about 600 million in 1910. By 2050, the
Christian population is expected to exceed 3 billion. According to a 2012 Pew Research Center survey Christianity will remain the world's largest religion in
2050, if current trends continue.
</item 53>

<item 54>
Jews
Genetic studies on Jews show that most Jews worldwide bear a common genetic heritage which originates in the Middle East, and that they bear their strongest
resemblance to the peoples of the Fertile Crescent. The genetic composition of different Jewish groups shows that Jews share a common genetic pool dating back
4,000 years, as a marker of their common ancestral origin. Despite their long-term separation and beside their shared genetic origin, Jews also maintained a
common culture, tradition, and language.
</item 54>

<item 55>
Szlachta
Prior to the Reformation, the Polish nobility were mostly either Roman Catholic or Orthodox with a small group of Muslims. Many families, however, soon adopted
the Reformed faiths. After the Counter-Reformation, when the Roman Catholic Church regained power in Poland, the nobility became almost exclusively Catholic,
despite the fact that Roman Catholicism was not the majority religion in Commonwealth (the Catholic and Orthodox churches each accounted for some 40% of all
citizens population, with the remaining 20% being Jews or members of Protestant denominations). In the 18th century, many followers of Jacob Frank joined the
ranks of Jewish-descended Polish gentry. Although Jewish religion wasn't usually a pretext to block or deprive of noble status, some laws favoured religious
conversion from Judaism to Christianity (see: Neophyte) by rewarding it with ennoblement.
</item 55>

<item 56>
Boston
According to a 2014 study by the Pew Research Center, 57% of the population of the city identified themselves as Christians, with 25% professing attendance at a
variety of churches that could be considered Protestant, and 29% professing Roman Catholic beliefs. while 33% claim no religious affiliation. The same study
says that other religions (including Judaism, Buddhism, Islam, and Hinduism) collectively make up about 10% of the population.
</item 56>

<item 57>
2011 Census of India
As per 2011 census, six major faiths - Hindus, Muslims, Christians, Sikhs, Buddhists, Jains make up over 99.4% of India's 1.21 billion population, while`` other
religions, persuasions'' (ORP) count is 8.2 million. Among the ORP faiths, six faiths - 4.957 million - strong Sarnaism, 1.026 million - strong Gond, 506,000 -
strong Sari, Donyi - Polo (302,000) in Arunachal Pradesh, Sanamahism (222,000) in Manipur, Khasi (138,000) in Meghalaya dominate. Maharashtra is having the
highest number of atheists in the country with 9,652 such people, followed by Kerala.
</item 57>

<item 58>
Thuringia
In July 2013, there were 41,000 non-Germans by citizenship living in Thuringia (1.9% of the population − among the smallest proportions of any state in
Germany). Nevertheless, the number rose from 33,000 in July 2011, an increase of 24% in only two years. About 4% of the population are migrants (including
persons that already received the German citizenship). The biggest groups of foreigners by citizenship are (as of 2012): Russians (3,100), Poles (3,000),
Vietnamese (2,800), Turks (2,100) and Ukrainians (2,000). The amount of foreigners varies between regions: the college towns Erfurt, Jena, Weimar and Ilmenau
have the highest rates, whereas there are almost no migrants living in the most rural smaller municipalities.
</item 58>

<item 59>
Modern history
It is possible that around 62 million people died in the war; estimates vary greatly. About 60% of all casualties were civilians, who died as a result of
disease, starvation, genocide (in particular, the Holocaust), and aerial bombing. The former Soviet Union and China suffered the most casualties. Estimates
place deaths in the Soviet Union at around 23 million, while China suffered about 10 million. No country lost a greater portion of its population than Poland:
approximately 5.6 million, or 16%, of its pre-war population of 34.8 million died.
</item 59>

<item 60>
Revival of the Hebrew language
The revival of the Hebrew language took place in Europe and Israel toward the end of the 19th century and into the 20th century, through which the language's
usage changed from the sacred language of Judaism to a spoken and written language used for daily life in Israel. The process began as Jews started arriving in
Palestine in the first half of the nineteenth century and used Hebrew as a lingua franca. However, a parallel development in Europe changed Hebrew from
primarily a sacred liturgical language into a literary language which played a key role in the development of nationalist educational programs. Modern Hebrew,
along with Modern Arabic, has been an official language in Israel since the British Mandate of Palestine, a situation that continued after the Israeli
Declaration of Independence in 1948. More than purely a linguistic process, the revival of Hebrew was utilized by Jewish modernization and political movements,
and became a tenet of the ideology associated with settlement of the land, Zionism and Israeli policy.
</item 60>

<item 61>
Jews
Judaism shares some of the characteristics of a nation, an ethnicity, a religion, and a culture, making the definition of who is a Jew vary slightly depending
on whether a religious or national approach to identity is used. Generally, in modern secular usage Jews include three groups: people who were born to a Jewish
family regardless of whether or not they follow the religion, those who have some Jewish ancestral background or lineage (sometimes including those who do not
have strictly matrilineal descent), and people without any Jewish ancestral background or lineage who have formally converted to Judaism and therefore are
followers of the religion.
</item 61>

<item 62>
Infection
A number of studies have reported associations between pathogen load in an area and human behavior. Higher pathogen load is associated with decreased size of
ethnic and religious groups in an area. This may be due high pathogen load favoring avoidance of other groups, which may reduce pathogen transmission, or a high
pathogen load preventing the creation of large settlements and armies that enforce a common culture. Higher pathogen load is also associated with more
restricted sexual behavior, which may reduce pathogen transmission. It also associated with higher preferences for health and attractiveness in mates. Higher
fertility rates and shorter or less parental care per child is another association that may be a compensation for the higher mortality rate. There is also an
association with polygyny which may be due to higher pathogen load, making selecting males with a high genetic resistance increasingly important. Higher
pathogen load is also associated with more collectivism and less individualism, which may limit contacts with outside groups and infections. There are
alternative explanations for at least some of the associations although some of these explanations may in turn ultimately be due to pathogen load.
</item 62>

<item 63>
Switzerland
Christianity is the predominant religion of Switzerland (about 71% of resident population and 75% of Swiss citizens), divided between the Catholic Church
(38.21% of the population), the Swiss Reformed Church (26.93%), further Protestant churches (2.89%) and other Christian denominations (2.79%). There has been a
recent rise in Evangelicalism. Immigration has brought Islam (4.95%) and Eastern Orthodoxy (around 2%) as sizeable minority religions. According to a 2015 poll
by Gallup International, 12% of Swiss people self-identified as "convinced atheists."
</item 63>

<item 64>
Protestantism
There are more than 900 million Protestants worldwide,[ad] among approximately 2.4 billion Christians.[ae] In 2010, a total of more than 800 million included
300 million in Sub-Saharan Africa, 260 million in the Americas, 140 million in Asia-Pacific region, 100 million in Europe and 2 million in Middle East-North
Africa. Protestants account for nearly forty percent of Christians worldwide and more than one tenth of the total human population. Various estimates put the
percentage of Protestants in relation to the total number of world's Christians at 33%, 36%, 36.7%, and 40%, while in relation to the world's population at
11.6% and 13%.
</item 64>

<item 65>
Demographics of New Zealand
In 2050 the population is forecast to reach 5.3 million, the median age to rise from 36 years to 43 years and the percentage of people 60 years of age and older
rising from 18 percent to 29 percent. (The number of people aged 65 and over increased by 22 percent between the 2006 and 2013 censuses.) During early migration
in 1858, New Zealand had 131 males for every 100 females, but following changes in migration patterns and the modern longevity advantage of women, females came
to outnumber males in 1971. As of 2012 there are 0.99 males per female, with males dominating under 15 years and females dominating in the 65 years and older
range.
</item 65>

<item 66>
Switzerland
In 2012, resident foreigners made up 23.3% of the population. Most of these (64%) were from European Union or EFTA countries. Italians were the largest single
group of foreigners with 15.6% of total foreign population. They were closely followed by Germans (15.2%), immigrants from Portugal (12.7%), France (5.6%),
Serbia (5.3%), Turkey (3.8%), Spain (3.7%), and Austria (2%). Immigrants from Sri Lanka, most of them former Tamil refugees, were the largest group among people
of Asian origin (6.3%). Additionally, the figures from 2012 show that 34.7% of the permanent resident population aged 15 or over in Switzerland, i.e. 2,335,000
persons, had an immigrant background. A third of this population (853,000) held Swiss citizenship. Four fifths of persons with an immigration background were
themselves immigrants (first generation foreigners and native-born and naturalised Swiss citizens), whereas one fifth were born in Switzerland (second
generation foreigners and native-born and naturalised Swiss citizens).
</item 66>

<item 67>
Greeks
Another study from 2012 included 150 dental school students from University of Athens, the result showed that light hair colour (blonde/light ash brown) was
predominant in 10.7% of the students. 36% had medium hair colour (Light brown/Medium darkest brown). 32% had darkest brown and 21% black (15.3 off black, 6%
midnight black). In conclusion the hair colour of young Greeks are mostly brown, ranging from light to dark brown. with significant minorities having black and
blonde hair. The same study also showed that the eye colour of the students was 14.6% blue/green, 28% medium (light brown) and 57.4% dark brown.
</item 67>

<item 68>
Race (human categorization)
Abu el-Haj argues that genomics and the mapping of lineages and clusters liberates "the new racial science from the older one by disentangling ancestry from
culture and capacity."[citation needed] As an example, she refers to recent work by Hammer et al., which aimed to test the claim that present-day Jews are more
closely related to one another than to neighbouring non-Jewish populations. Hammer et al. found that the degree of genetic similarity among Jews shifted
depending on the locus investigated, and suggested that this was the result of natural selection acting on particular loci. They focused on the non-recombining
Y-chromosome to "circumvent some of the complications associated with selection".
</item 68>

<item 69>
Protestantism
In European countries which were most profoundly influenced by the Reformation, Protestantism still remains the most practiced religion. These include the
Nordic countries and the United Kingdom. In other historical Protestant strongholds such as Germany, the Netherlands, Switzerland, Latvia, Estonia and Hungary,
it remains one of the most popular religions. Although Czech Republic was the site of one of the most significant pre-reformation movements, there are only few
Protestant adherents; mainly due to historical reasons like persecution of Protestants by the Catholic Habsburgs, restrictions during the Communist rule, and
also the ongoing secularization. Over the last several decades, religious practice has been declining as secularization has increased. According to a 2012 study
about Religiosity in the European Union in 2012 by Eurobarometer, Protestants made up 12% of the EU population. According to Pew Research Center, Protestants
constituted nearly one fifth (or 17.8%) of the continent's Christian population in 2010. Clarke and Beyer estimate that Protestants constituted 15% of all
Europeans in 2009, while Noll claims that less than 12% of them lived in Europe in 2010.
</item 69>

<item 70>
Szlachta
Poland's nobility were also more numerous than those of all other European countries, constituting some 10–12% of the total population of historic
Polish–Lithuanian Commonwealth also some 10–12% among ethnic Poles on ethnic Polish lands (part of Commonwealth), but up to 25% of all Poles worldwide (szlachta
could dispose more of resources to travels and/or conquering), while in some poorer regions (e.g., Mazowsze, the area centred on Warsaw) nearly 30%. However,
according to  szlachta comprised around 8% of the total population in 1791 (up from 6.6% in the 16th century), and no more than 16% of the Roman Catholic
(mostly ethnically Polish) population. It should be noted, though, that Polish szlachta usually incorporated most local nobility from the areas that were
absorbed by Poland–Lithuania (Ruthenian boyars, Livonian nobles, etc.)
</item 70>

<item 71>
Myanmar
According to Pew Research, 7% of the population identifies as Christian; 4% as Muslim; 1% follows traditional animistic beliefs; and 2% follow other religions,
including Mahayana Buddhism, Hinduism, and East Asian religions. However, according to a US State Department's 2010 international religious freedom report,
official statistics are alleged to underestimate the non-Buddhist population. Independent researchers put the Muslim population at 6 to 10% of the
population[citation needed]. Jehovah's Witnesses have been present since 1914 and have about 80 congregations around the country and a branch office in Yangon
publishing in 16 languages. A tiny Jewish community in Rangoon had a synagogue but no resident rabbi to conduct services.
</item 71>

<item 72>
New Zealand
The 2013 New Zealand census enumerated a resident population of 4,242,048, an increase of 5.3% over the 2006 figure. As of June 2019, the total population has
risen to an estimated 4,968,960. In 2018 the median age of the New Zealand population was 38.1 years.New Zealand is a predominantly urban country, with 73.0% of
the population living in the seventeen main urban areas (i.e. population 30,000 or greater) and 55.1% living in the four largest cities of Auckland,
Christchurch, Wellington, and Hamilton. New Zealand cities generally rank highly on international livability measures. For instance, in 2016 Auckland was ranked
the world's third most liveable city and Wellington the twelfth by the Mercer Quality of Living Survey.Life expectancy for New Zealanders in 2012 was 84 years
for females, and 80.2 years for males. Life expectancy at birth is forecast to increase from 80 years to 85 years in 2050 and infant mortality is expected to
decline.
</item 72>

<item 73>
Christian
According to 2012 Pew Research Center survey if current trends continue, Christianity will remains the world's largest religion by year 2050. By 2050, the
Christian population is expected to exceed 3 billion. While Muslims have an average of 3.1 children per woman—the highest rate of all religious groups.
Christians are second, with 2.7 children per woman. High birth rates and conversion were cited as the reason for the Christian population growths. A 2015 study
found that approximately 10.2 million Muslim converted to Christianity. Christianity is growing in Africa, Asia, Latin America, Muslim world, and Oceania.
</item 73>

<item 74>
World population
In demographics, the world population is the total number of humans currently living. The world population was estimated to have reached 7.6 billion as of
December 2017. The India estimates it will further increase to 11.8 billion by the year 2100.
</item 74>

<item 75>
Ashkenazi Jews
A study of haplotypes of the Y-chromosome, published in 2000, addressed the paternal origins of Ashkenazi Jews. Hammer et al. found that the Y-chromosome of
Ashkenazi and Sephardic Jews contained mutations that are also common among Middle Eastern peoples, but uncommon in the general European population. This
suggested that the male ancestors of the Ashkenazi Jews could be traced mostly to the Middle East. The proportion of male genetic admixture in Ashkenazi Jews
amounts to less than 0.5% per generation over an estimated 80 generations, with "relatively minor contribution of European Y chromosomes to the Ashkenazim," and
a total admixture estimate "very similar to Motulsky's average estimate of 12.5%." This supported the finding that "Diaspora Jews from Europe, Northwest Africa,
and the Near East resemble each other more closely than they resemble their non-Jewish neighbors." "Past research found that 50–80 percent of DNA from the
Ashkenazi Y chromosome, which is used to trace the male lineage, originated in the Near East," Richards said.
</item 75>

<item 76>
Israel
With successive Persian rule, the region, divided between Syria-Coele province and later the autonomous Yehud Medinata, was gradually developing back into urban
society, largely dominated by Judeans. The Greek conquests largely skipped the region without any resistance or interest. Incorporated into Ptolemaic and
finally Seleucid Empires, the southern Levant was heavily hellenized, building the tensions between Judeans and Greeks. The conflict erupted in 167 BCE with the
Maccabean Revolt, which succeeded in establishing an independent Hasmonean Kingdom in Judah, which later expanded over much of modern Israel, as the Seleucids
gradually lost control in the region.
</item 76>

<item 77>
Ethiopia
Ethiopia's population has grown from 33.5 million in 1983 to 87.9 million in 2014. The population was only about 9 million in the 19th century. The 2007
Population and Housing Census results show that the population of Ethiopia grew at an average annual rate of 2.6% between 1994 and 2007, down from 2.8% during
the period 1983–1994. Currently, the population growth rate is among the top ten countries in the world. The population is forecast to grow to over 210 million
by 2060, which would be an increase from 2011 estimates by a factor of about 2.5.
</item 77>

<item 78>
New Haven, Connecticut
Previous influxes among ethnic groups have been African-Americans in the postwar era, and Irish, Italian and (to a lesser degree) Slavic peoples in the prewar
period.
</item 78>

<item 79>
2011 Census of India
The religious data on India Census 2011 was released by the Government of India on 25 August 2015. Hindus are 79.8% (966.3 million), while Muslims are 14.23%
(172.2 million) in India. and Christians are 2.30% (28.7 million). According to the 2011 Census of India, there are 57,264 Parsis in India. For the first time,
a ``No religion ''category was added in the 2011 census. 2.87 million were classified as people belonging to`` No Religion'' in India in the 2011 census 0.24%
of India's population of 1.21 billion. Given below is the decade - by - decade religious composition of India until the 2011 census. There are six religions in
India that have been awarded ``National Minority ''status - Muslims, Christians, Sikhs, Jains, Buddhists and Parsis. Sunnis, Shias, Bohras, Agakhanis and
Ahmadiyyas were identified as sects of Islam in India.
</item 79>

<item 80>
Prevalence of circumcision
The prevalence of circumcision is the percentage of males in a given population who have been circumcised. The rates vary widely by country, from 1% in Japan,
to 2% in Spain and Sweden, to 58% in the United States, to more than 80% in Muslim - majority countries. Worldwide it is estimated that 25% to 33% of males are
circumcised, by various sources.
</item 80>

<item 81>
Ottoman Empire
Until the second half of the 15th century the empire had a Christian majority, under the rule of a Muslim minority. In the late 19th century, the non-Muslim
population of the empire began to fall considerably, not only due to secession, but also because of migratory movements. The proportion of Muslims amounted to
60% in the 1820s, gradually increasing to 69% in the 1870s and then to 76% in the 1890s. By 1914, only 19.1% of the empire's population was non-Muslim, mostly
made up of Christian Greeks, Assyrians, Armenians, and Jews.
</item 81>

<item 82>
Abrahamic religions
The Abrahamic religions, also referred to collectively as Abrahamism, are a group of Semitic - originated religious communities of faith that claim descent from
the practices of the ancient Israelites and the worship of the God of Abraham. The term derives from a figure from the Bible known as Abraham. Abrahamic
religion was able to spread globally through Christianity being adopted by the Roman Empire in the 4th century and the Islamic Empire from the 7th century
onward. As a consequence, today the Abrahamic religions are one of the major divisions in comparative religion (along with Indian, Iranian, and East Asian
religions). Judaism, Christianity, and Islam are the largest Abrahamic religions in terms of numbers of adherents.
</item 82>

<item 83>
Hinduism in India
Hinduism is the largest religion in India, with 81.2% of the population identifying themselves as Hindus, that accounts for 1.2 billion Hindus in India as of
National Census of India, while 12.2% of the population follow Islam and the remaining 6.6% adhere to other religions (such as Christianity, Sikhism, Buddhism,
Jainism, various indigenous ethnically - bound faiths, Atheism and Irreligion). The vast majority of Hindus in India belong to Shaivite and Vaishnavite
denominations. India is one of the three countries in the world (Nepal and Mauritius being the other two) where Hinduism is the majority.
</item 83>

<item 84>
Ashkenazi Jews
In the generations after emigration from the west, Jewish communities in places like Poland, Russia, and Belarus enjoyed a comparatively stable socio-political
environment. A thriving publishing industry and the printing of hundreds of biblical commentaries precipitated the development of the Hasidic movement as well
as major Jewish academic centers. After two centuries of comparative tolerance in the new nations, massive westward emigration occurred in the 19th and 20th
centuries in response to pogroms in the east and the economic opportunities offered in other parts of the world. Ashkenazi Jews have made up the majority of the
American Jewish community since 1750.
</item 84>

<item 85>
World population
10 most populous countries Rank Country / Territory Population Date Approx.% of world population Source China 1,390,040,000 March 29, 2018 18.3% India
1,329,760,000 March 29, 2018 17.5% United States 326,870,000 March 29, 2018 4.29% Indonesia 261,600,000 October 31, 2016 3.44% 5 Pakistan 211,059,000 March 29,
2018 2.77% 6 Brazil 208,846,000 March 29, 2018 2.74% 7 Nigeria 188,500,000 October 31, 2016 2.48% 8 Bangladesh 164,237,000 March 29, 2018 2.16% 9 Russia
146,773,226 June 1, 2017 1.93% 10 Japan 126,670,000 September 1, 2017 1.66%
</item 85>

<item 86>
Germany
Most of the Muslims are Sunnis and Alevites from Turkey, but there are a small number of Shi'ites, Ahmadiyyas and other denominations.Other religions comprising
less than one per cent of Germany's population are Buddhism with 270,000 adherents, Judaism with 200,000 adherents, and Hinduism with some 100,000 adherents.
All other religious communities in Germany have fewer than 50,000 adherents each.
</item 86>

<item 87>
Religion in the United States
The majority of U.S. adults self - identify as Christians, while close to a quarter claim no religious affiliation. According to a 2014 study by the Pew
Research Center, 70.6% of the adult population identified themselves as Christians, with 46.5% professing attendance at a variety of churches that could be
considered Protestant, and 20.8% professing Catholic beliefs. The same study says that other religions (including Judaism, Buddhism, Hinduism, and Islam)
collectively make up about 6% of the population. According to a 2012 survey by the Pew forum, 36% of U.S. adults state that they attend services nearly every
week or more. According to a 2016 Gallup poll, Mississippi with 63% of its adult population described as very religious (say that religion is important to them
and attend religious services almost every week) is the most religious state in the country, while New Hampshire with only 20% as very religious is the least
religious state.
</item 87>

<item 88>
Jews
Subsequent studies carried out by Feder et al. confirmed the large portion of non-local maternal origin among Ashkenazi Jews. Reflecting on their findings
related to the maternal origin of Ashkenazi Jews, the authors conclude "Clearly, the differences between Jews and non-Jews are far larger than those observed
among the Jewish communities. Hence, differences between the Jewish communities can be overlooked when non-Jews are included in the comparisons."
</item 88>

<item 89>
Israel
Since the existence of the earliest Jewish diaspora, many Jews have aspired to return to "Zion" and the "Land of Israel", though the amount of effort that
should be spent towards such an aim was a matter of dispute. The hopes and yearnings of Jews living in exile are an important theme of the Jewish belief system.
After the Jews were expelled from Spain in 1492, some communities settled in Palestine. During the 16th century, Jewish communities struck roots in the Four
Holy Cities—Jerusalem, Tiberias, Hebron, and Safed—and in 1697, Rabbi Yehuda Hachasid led a group of 1,500 Jews to Jerusalem. In the second half of the 18th
century, Eastern European opponents of Hasidism, known as the Perushim, settled in Palestine.
</item 89>

<item 90>
Nigeria
According to a 2001 report from The World Factbook by CIA, about 50% of Nigeria's population is Muslim, 40% are Christians and 10% adhere to local religions.
But in some recent report, the Christian population is now sightly larger than the Muslim population. An 18 December 2012 report on religion and public life by
the Pew Research Center stated that in 2010, 49.3 percent of Nigeria's population was Christian, 48.8 percent was Muslim, and 1.9 percent were followers of
indigenous and other religions, or unaffiliated. Additionally, the 2010s census of Association of Religion Data Archives has reported that 46.5 percent of the
total population is Christian, slightly bigger than the Muslim population of 45.5 percent, and that 7.7 percent are members of other religious groups.
</item 90>

<item 91>
Ashkenazi Jews
A 2010 study on Jewish ancestry by Atzmon-Ostrer et al. stated "Two major groups were identified by principal component, phylogenetic, and identity by descent
(IBD) analysis: Middle Eastern Jews and European/Syrian Jews. The IBD segment sharing and the proximity of European Jews to each other and to southern European
populations suggested similar origins for European Jewry and refuted large-scale genetic contributions of Central and Eastern European and Slavic populations to
the formation of Ashkenazi Jewry", as both groups – the Middle Eastern Jews and European/Syrian Jews – shared common ancestors in the Middle East about 2500
years ago. The study examines genetic markers spread across the entire genome and shows that the Jewish groups (Ashkenazi and non Ashkenazi) share large swaths
of DNA, indicating close relationships and that each of the Jewish groups in the study (Iranian, Iraqi, Syrian, Italian, Turkish, Greek and Ashkenazi) has its
own genetic signature but is more closely related to the other Jewish groups than to their fellow non-Jewish countrymen.
</item 91>

<item 92>
Race (human categorization)
Coop et al. (2009) found "a selected allele that strongly differentiates the French from both the Yoruba and Han could be strongly clinal across Europe, or at
high frequency in Europe and absent elsewhere, or follow any other distribution according to the geographic nature of the selective pressure. However, we see
that the global geographic distributions of these putatively selected alleles are largely determined simply by their frequencies in Yoruba, French and Han
(Figure 3). The global distributions fall into three major geographic patterns that we interpret as non-African sweeps, west Eurasian sweeps and East Asian
sweeps, respectively."
</item 92>

<item 93>
Religion in the United States
The majority of U.S. adults self - identify as Christians, while close to a quarter claim no religious affiliation. According to a 2014 study by the Pew
Research Center, 70.6% of the adult population identified themselves as Christians, with 46.5% professing attendance at a variety of churches that could be
considered Protestant, and 20.8% professing Catholic beliefs. The same study says that other religions (including Judaism, Buddhism, Hinduism, and Islam)
collectively make up about 6% of the population. According to a 2012 survey by the Pew forum, 36% of U.S. adults state that they attend services nearly every
week or more. According to a 2016 Gallup poll, Mississippi (with 63% of its adult population described as very religious, saying that religion is important to
them and attending religious services almost every week) is the most religious state in the country, while New Hampshire (with only 20% of its adult population
described as very religious) is the least religious state.
</item 93>

<item 94>
Ashkenazi Jews
A 2006 study found Ashkenazi Jews to be a clear, homogeneous genetic subgroup. Strikingly, regardless of the place of origin, Ashkenazi Jews can be grouped in
the same genetic cohort – that is, regardless of whether an Ashkenazi Jew's ancestors came from Poland, Russia, Hungary, Lithuania, or any other place with a
historical Jewish population, they belong to the same ethnic group. The research demonstrates the endogamy of the Jewish population in Europe and lends further
credence to the idea of Ashkenazi Jews as an ethnic group. Moreover, though intermarriage among Jews of Ashkenazi descent has become increasingly common, many
Haredi Jews, particularly members of Hasidic or Hareidi sects, continue to marry exclusively fellow Ashkenazi Jews. This trend keeps Ashkenazi genes prevalent
and also helps researchers further study the genes of Ashkenazi Jews with relative ease. It is noteworthy that these Haredi Jews often have extremely large
families.
</item 94>

<item 95>
New York City
The city's population in 2010 was 44% white (33.3% non-Hispanic white), 25.5% black (23% non-Hispanic black), 0.7% Native American, and 12.7% Asian. Hispanics
of any race represented 28.6% of the population, while Asians constituted the fastest-growing segment of the city's population between 2000 and 2010; the
non-Hispanic white population declined 3 percent, the smallest recorded decline in decades; and for the first time since the Civil War, the number of blacks
declined over a decade.
</item 95>

<item 96>
Ashkenazi Jews
The origins of the Ashkenazim are obscure, and many theories have arisen speculating about their ultimate provenance. The most well supported theory is the one
that details a Jewish migration through what is now Italy and other parts of southern Europe. The historical record attests to Jewish communities in southern
Europe since pre-Christian times. Many Jews were denied full Roman citizenship until 212 CE, when Emperor Caracalla granted all free peoples this privilege.
Jews were required to pay a poll tax until the reign of Emperor Julian in 363. In the late Roman Empire, Jews were free to form networks of cultural and
religious ties and enter into various local occupations. But, after Christianity became the official religion of Rome and Constantinople in 380, Jews were
increasingly marginalized.
</item 96>

<item 97>
Demographics of China
China is the most populated country in the world and its national population density (137 / km) is similar to those of Switzerland and the Czech Republic. The
overall population density of China conceals major regional variations, the western and northern part have a few million people, while eastern half has about
1.3 billion. The vast majority of China's population lives near the east in major cities.
</item 97>

<item 98>
Ashkenazi Jews
France's blended Jewish community is typical of the cultural recombination that is going on among Jews throughout the world. Although France expelled its
original Jewish population in the Middle Ages, by the time of the French Revolution, there were two distinct Jewish populations. One consisted of Sephardic
Jews, originally refugees from the Inquisition and concentrated in the southwest, while the other community was Ashkenazi, concentrated in formerly German
Alsace, and speaking mainly Yiddish. The two communities were so separate and different that the National Assembly emancipated them separately in 1790 and 1791.
</item 98>

<item 99>
Demographics of New Zealand
Age structure 0 -- 14 years 19.6% 15 -- 64 years 65.5% 65 and over 14.9% Sex ratio Total 0.97 males / female Under 15 1.05 males / female 15 -- 64 years 0.97
males / female 65 and over 0.87 males / female Nationality Nationality New Zealander Major ethnic European 74.0% Minor ethnic Māori 14.9% Asian 11.8% Pacific
peoples 7.4% Language Official English 96.1% Māori 3.7% New Zealand Sign Language 0.5%
</item 99>

<item 100>
European Russia
European Russia is the western part of Russia that is a part of Eastern Europe. With a population of 110 million people, European Russia has about 77% of
Russia's population, but covers less than 25% of Russia's territory. European Russia includes Moscow and Saint Petersburg, the two largest cities in Russia.
</item 100>
=== END ITEM id=26d94edf58665e4e ===
