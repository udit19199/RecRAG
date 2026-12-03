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

=== ITEM id=f4036c191f2f14ae ===
Gold sentences and facts:
Sentence 0: Sony Music Entertainment Inc. (sometimes known as Sony Music or by the initials, SME) is an American music corporation managed and operated by Sony Corporation of America (SCA), a subsidiary of Japanese conglomerate Sony Corporation. In 1929, the enterprise was first founded as American Record Corporation (ARC) and, in 1938, was renamed Columbia Recording Corporation, following ARC's acquisition by CBS. In 1966, the company was reorganized to become CBS Records. In 1987, Sony Corporation of Japan bought the company, and in 1991, renamed it SME. It is the world's second largest recorded music company, after Universal Music Group.
  Fact 0.0: Sony Music Entertainment Inc. (sometimes known as Sony Music or SME) is an American music corporation.
  Fact 0.1: Sony Music Entertainment Inc. is managed and operated by Sony Corporation of America (SCA).
  Fact 0.2: Sony Corporation of America (SCA) is a subsidiary of Japanese conglomerate Sony Corporation.
  Fact 0.3: In 1929, the enterprise was first founded as American Record Corporation (ARC).
  Fact 0.4: In 1938, ARC was renamed Columbia Recording Corporation, following ARC's acquisition by CBS.
  Fact 0.5: In 1966, the company was reorganized to become CBS Records.
  Fact 0.6: In 1987, Sony Corporation of Japan bought the company.
  Fact 0.7: In 1991, the company was renamed SME.
  Fact 0.8: SME is the world's second largest recorded music company, after Universal Music Group.
Sentence 1: Around the start of the 20th century, a growing population of Asian Americans lived in or near Santa Monica and Venice. A Japanese fishing village was located near the Long Wharf while small numbers of Chinese lived or worked in both Santa Monica and Venice. The two ethnic minorities were often viewed differently by White Americans who were often well-disposed towards the Japanese but condescending towards the Chinese. The Japanese village fishermen were an integral economic part of the Santa Monica Bay community.
  Fact 1.0: Around the start of the 20th century, a growing population of Asian Americans lived in or near Santa Monica and Venice.
  Fact 1.1: A Japanese fishing village was located near the Long Wharf.
  Fact 1.2: Small numbers of Chinese lived or worked in both Santa Monica and Venice.
  Fact 1.3: White Americans often viewed the Japanese and the Chinese differently.
  Fact 1.4: White Americans were often well-disposed towards the Japanese.
  Fact 1.5: White Americans were often condescending towards the Chinese.
  Fact 1.6: The Japanese village fishermen were an integral economic part of the Santa Monica Bay community.
Sentence 2: The Right Stuff Records is a reissue record label that was part of EMI, which is now owned by Universal Music Group and is based out of Santa Monica, California.
  Fact 2.0: The Right Stuff Records is a reissue record label.
  Fact 2.1: The Right Stuff Records was part of EMI.
  Fact 2.2: EMI is now owned by Universal Music Group.
  Fact 2.3: The Right Stuff Records is based out of Santa Monica, California.
Sentence 3: Four songs were included as bonus tracks to the single release of "Vilaiyaadu Mankatha", all of which were part of earlier soundtracks by Yuvan Shankar Raja and were marketed by Sony Music Entertainment. The four songs - "Dia Dia Dole" performed by Suchitra for the film "Avan Ivan", "Goa" from the same-titled film featuring vocals by Krish, Ranjith, Tanvi Shah, Suchitra, Chynk Showtyme and Pav Bundy, "Yogi Yogi Thaan" from "Yogi" sung by Blaaze and Neha Bhasin and the title track from "Theeradha Vilaiyattu Pillai" rendered by Andrea Jeremiah, Tanvi Shah, Vinaitha and Ranjith - were added in their original composition without any variation.
  Fact 3.0: Four songs were included as bonus tracks to the single release of 'Vilaiyaadu Mankatha'.
  Fact 3.1: All four songs were part of earlier soundtracks by Yuvan Shankar Raja.
  Fact 3.2: All four songs were marketed by Sony Music Entertainment.
  Fact 3.3: 'Dia Dia Dole' was performed by Suchitra for the film 'Avan Ivan'.
  Fact 3.4: 'Goa' is from the same-titled film and features vocals by Krish, Ranjith, Tanvi Shah, Suchitra, Chynk Showtyme and Pav Bundy.
  Fact 3.5: 'Yogi Yogi Thaan' is from 'Yogi' and was sung by Blaaze and Neha Bhasin.
  Fact 3.6: The title track from 'Theeradha Vilaiyattu Pillai' was rendered by Andrea Jeremiah, Tanvi Shah, Vinaitha and Ranjith.
  Fact 3.7: The four songs were added in their original composition without any variation.

Retrieved items:
<item 1>
Liberia
Numerous immigrants have come as merchants and become a major part of the business community, including Lebanese, Indians, and other West African nationals.
There is a high percentage of interracial marriage between ethnic Liberians and the Lebanese, resulting in a significant mixed-race population especially in and
around Monrovia. A small minority of Liberians of European descent reside in the country.[better source needed] The Liberian constitution restricts citizenship
to people of Black African descent.
</item 1>

<item 2>
Race (human categorization)
Coop et al. (2009) found "a selected allele that strongly differentiates the French from both the Yoruba and Han could be strongly clinal across Europe, or at
high frequency in Europe and absent elsewhere, or follow any other distribution according to the geographic nature of the selective pressure. However, we see
that the global geographic distributions of these putatively selected alleles are largely determined simply by their frequencies in Yoruba, French and Han
(Figure 3). The global distributions fall into three major geographic patterns that we interpret as non-African sweeps, west Eurasian sweeps and East Asian
sweeps, respectively."
</item 2>

<item 3>
London
London is also home to sizeable Muslim, Hindu, Sikh, and Jewish communities. Notable mosques include the East London Mosque in Tower Hamlets, London Central
Mosque on the edge of Regent's Park and the Baitul Futuh Mosque of the Ahmadiyya Muslim Community. Following the oil boom, increasing numbers of wealthy Hindus
and Middle-Eastern Muslims have based themselves around Mayfair and Knightsbridge in West London. There are large Muslim communities in the eastern boroughs of
Tower Hamlets and Newham. Large Hindu communities are in the north-western boroughs of Harrow and Brent, the latter of which is home to Europe's largest Hindu
temple, Neasden Temple. London is also home to 42 Hindu temples. There are Sikh communities in East and West London, particularly in Southall, home to one of
the largest Sikh populations and the largest Sikh temple outside India.
</item 3>

<item 4>
Santa Monica, California
Around the start of the 20th century, a growing population of Asian Americans lived in or near Santa Monica and Venice. A Japanese fishing village was located
near the Long Wharf while small numbers of Chinese lived or worked in both Santa Monica and Venice. The two ethnic minorities were often viewed differently by
White Americans who were often well-disposed towards the Japanese but condescending towards the Chinese. The Japanese village fishermen were an integral
economic part of the Santa Monica Bay community.
</item 4>

<item 5>
Kuthenkully
Kuthenkully or Kuthenkuli is a village in Tamil Nadu, India. It is in the Radhapuram taluk of Tirunelveli district. It gets its name from "kuthen" which means
the Hindu god Shiva who does "kazhi nadanam" or cosmic dance.
</item 5>

<item 6>
2011 Census of India
The religious data on India Census 2011 was released by the Government of India on 25 August 2015. Hindus are 79.8% (966.3 million), while Muslims are 14.23%
(172.2 million) in India. and Christians are 2.30% (28.7 million). According to the 2011 Census of India, there are 57,264 Parsis in India. For the first time,
a ``No religion ''category was added in the 2011 census. 2.87 million were classified as people belonging to`` No Religion'' in India in the 2011 census 0.24%
of India's population of 1.21 billion. Given below is the decade - by - decade religious composition of India until the 2011 census. There are six religions in
India that have been awarded ``National Minority ''status - Muslims, Christians, Sikhs, Jains, Buddhists and Parsis. Sunnis, Shias, Bohras, Agakhanis and
Ahmadiyyas were identified as sects of Islam in India.
</item 6>

<item 7>
Onamia, Minnesota
As of the census of 2010, there were 878 people, 349 households, and 167 families residing in the city. The population density was 914.6 inhabitants per square
mile (353.1/km2). There were 398 housing units at an average density of 414.6 per square mile (160.1/km2). The racial makeup of the city was 83.0% White, 2.3%
African American, 9.9% Native American, 0.7% Asian, 0.3% from other races, and 3.8% from two or more races. Hispanic or Latino of any race were 1.7% of the
population.
</item 7>

<item 8>
Oklahoma City
There are numerous community and international newspapers locally that cater to the city's ethnic mosaic; such as The Black Chronicle, headquartered in the
Eastside, the OK VIETIMES and Oklahoma Chinese Times, located in Asia District, and various Hispanic community publications. The Campus is the student newspaper
at Oklahoma City University. Gay publications include The Gayly Oklahoman.
</item 8>

<item 9>
Browns Valley, Minnesota
As of the census of 2000, there were 690 people, 285 households, and 171 families residing in the city.  The population density was 878.5 people per square mile
(337.2/km²).  There were 317 housing units at an average density of 403.6 per square mile (154.9/km²).  The racial makeup of the city was 82.61% White, 15.80%
Native American, 0.43% Asian, 0.14% Pacific Islander, 0.14% from other races, and 0.87% from two or more races. Hispanic or Latino of any race were 1.74% of the
population.
</item 9>

<item 10>
Hyderabad
Although the city is not particularly noted for theatre and drama, the state government promotes theatre with multiple programmes and festivals in such venues
as the Ravindra Bharati, Shilpakala Vedika and Lalithakala Thoranam. Although not a purely music oriented event, Numaish, a popular annual exhibition of local
and national consumer products, does feature some musical performances. The city is home to the Telugu film industry, popularly known as Tollywood and as of
2012[update], produces the second largest number of films in India behind Bollywood. Films in the local Hyderabadi dialect are also produced and have been
gaining popularity since 2005. The city has also hosted international film festivals such as the International Children's Film Festival and the Hyderabad
International Film Festival. In 2005, Guinness World Records declared Ramoji Film City to be the world's largest film studio.
</item 10>

<item 11>
Hinduism in India
Hinduism is the largest religion in India, with 81.2% of the population identifying themselves as Hindus, that accounts for 1.2 billion Hindus in India as of
National Census of India, while 12.2% of the population follow Islam and the remaining 6.6% adhere to other religions (such as Christianity, Sikhism, Buddhism,
Jainism, various indigenous ethnically - bound faiths, Atheism and Irreligion). The vast majority of Hindus in India belong to Shaivite and Vaishnavite
denominations. India is one of the three countries in the world (Nepal and Mauritius being the other two) where Hinduism is the majority.
</item 11>

<item 12>
Multiracial Americans
Some multiracial individuals feel marginalized by U.S. society. For example, when applying to schools or for a job, or when taking standardized tests, Americans
are sometimes asked to check boxes corresponding to race or ethnicity. Typically, about five race choices are given, with the instruction to "check only one."
While some surveys offer an "other" box, this choice groups together individuals of many different multiracial types (ex: European Americans/African-Americans
are grouped with Asian/Native American Indians).
</item 12>

<item 13>
San Diego
0.5% Pacific Islander (0.2% Guamanian, 0.1% Samoan, 0.1% Native Hawaiian), 12.3% from other races, and 5.1% from two or more races. The ethnic makeup of the
city was 28.8% Hispanic or Latino (of any race); 24.9% of the total population were Mexican American, and 0.6% were Puerto Rican.
</item 13>

<item 14>
Mumbai
According to the 2011 census, the population of Mumbai city was 12,479,608. The population density is estimated to be about 20,482 persons per square kilometre.
The living space is 4.5 square metres per person. Mumbai Metropolitan Region was home to 20,748,395 people by 2011. Greater Mumbai, the area under the
administration of the MCGM, has a literacy rate of 94.7%, higher than the national average of 86.7%. The number of slum-dwellers is estimated to be 9 million,
up from 6 million in 2001; that is, 62% of all Mumbaikars live in informal slums.
</item 14>

<item 15>
Pattaya Kelappanum Pandiya
"The Times of India" gave the film 1.5 stars out of 5 and wrote, ""Pattaya Kelappanum Pandiyaa" is very much a film from the 1990s. The problem is that it hews
closer to the dreary ones from the decade. It is the kind of film that stops for the director to utter a punchline to a joke before displaying his name in the
credit". "The New Indian Express" wrote, "The narration could have been crisper towards the latter part. "Pattaya..." may not have the best of screenplays, but
it’s a fairly watchable and a clean wholesome family entertainer thanks to humour quotient". Onlykollywood wrote: ""Pattaiya Kelapanum Paandiya" is just another
Tamil film which glorifies barbaric stalking in the first half and renders an atrocious justification in the second half. The only saving grace in the film is
its occasional situational comedies appearing out of nowhere".
</item 15>

<item 16>
Greece
Near the northern Greek borders there are also some Slavic–speaking groups, locally known as Slavomacedonian-speaking, most of whose members identify ethnically
as Greeks. Their dialects can be linguistically classified as forms of either Macedonian Slavic or Bulgarian. It is estimated that after the population
exchanges of 1923, Macedonia had 200,000 to 400,000 Slavic speakers. The Jewish community in Greece traditionally spoke Ladino (Judeo-Spanish), today maintained
only by a few thousand speakers. Other notable minority languages include Armenian, Georgian, and the Greco-Turkic dialect spoken by the Urums, a community of
Caucasus Greeks from the Tsalka region of central Georgia and ethnic Greeks from southeastern Ukraine who arrived in mainly Northern Greece as economic migrants
in the 1990s.
</item 16>

<item 17>
Mandal Commission
The Mandal Commission was established in India in 1979 by the Janata Party government under Prime Minister Morarji Desai with a mandate to ``identify the
socially or educationally backward. ''It was headed by Indian parliamentarian B.P. Mandal to consider the question of seat reservations and quotas for people to
redress caste discrimination, and used eleven social, economic, and educational indicators to determine backwardness. In 1980, the commission's report affirmed
the affirmative action practice under Indian law whereby members of Other Backward Classes (OBC), were given exclusive access to a certain portion of government
Jobs and slots in public universities, and recommended changes to these quotas, by 27% Mobilization on caste lines had followed the political empowerment of
ordinary citizens by the constitution of free India that allowed common people to politically assert themselves through the right to vote.
</item 17>

<item 18>
Valencia
The third largest city in Spain and the 24th most populous municipality in the European Union, Valencia has a population of 809,267 within its administrative
limits on a land area of 134.6 km2 (52 sq mi). The urban area of Valencia extending beyond the administrative city limits has a population of between 1,561,000
and 1,564,145. 1,705,742 or 2,300,000 or 2,516,818 people live in the Valencia metropolitan area. Between 2007 and 2008 there was a 14% increase in the foreign
born population with the largest numeric increases by country being from Bolivia, Romania and Italy.
</item 18>

<item 19>
Houston
According to the 2010 Census, whites made up 51% of Houston's population; 26% of the total population were non-Hispanic whites. Blacks or African Americans made
up 25% of Houston's population. American Indians made up 0.7% of the population. Asians made up 6% (1.7% Vietnamese, 1.3% Chinese, 1.3% Indian, 0.9% Pakistani,
0.4% Filipino, 0.3% Korean, 0.1% Japanese), while Pacific Islanders made up 0.1%. Individuals from some other race made up 15.2% of the city's population, of
which 0.2% were non-Hispanic. Individuals from two or more races made up 3.3% of the city. At the 2000 Census, there were 1,953,631 people and the population
density was 3,371.7 people per square mile (1,301.8/km²).
</item 19>

<item 20>
Race and ethnicity in the United States Census
President Franklin D. Roosevelt promoted a "good neighbor" policy that sought better relations with Mexico. In 1935 a federal judge ruled that three Mexican
immigrants were ineligible for citizenship because they were not white, as required by federal law. Mexico protested, and Roosevelt decided to circumvent the
decision and make sure the federal government treated Hispanics as white. The State Department, the Census Bureau, the Labor Department, and other government
agencies therefore made sure to uniformly classify people of Mexican descent as white. This policy encouraged the League of United Latin American Citizens in
its quest to minimize discrimination by asserting their whiteness.
</item 20>

<item 21>
Hinduism in Singapore
Hindu religion and culture in Singapore can be traced back to the 7th century AD, when Temasek was a trading post of Hindu-Buddhist Srivijaya empire. A
millennium later, a wave of immigrants from southern India were brought to Singapore, mostly as coolies and indentured labourers by the British East India
Company and colonial British Empire. As with Malay peninsula, the British administration sought to stabilise a reliable labour force in its regional plantation
and trading activities; it encouraged Hindus to bring family through the "kangani" system of migration, settle, build temples and segregated it into a community
that later became Little India.
</item 21>

<item 22>
Devara Naadalli
Devara Naadalli (, "In God's Own Country") is a 2016 Indian Kannada language political thriller film written and directed by B. Suresha, inspired by an article
that appeared on "The Times of India" in 1998, of an incident that occurred in a town in coastal Karnataka. It features an ensemble cast of Prakash Raj, Achyuth
Kumar, Mandya Ramesh and Sihi Kahi Chandru.
</item 22>

<item 23>
Asian Man Records
Asian Man Records is a DIY record label run by Mike Park in Monte Sereno, California. Park started a record label and began releasing music in 1989 under the
name Dill Records, with the Asian Man label established May 1996.
</item 23>

<item 24>
Switzerland
In 2012, resident foreigners made up 23.3% of the population. Most of these (64%) were from European Union or EFTA countries. Italians were the largest single
group of foreigners with 15.6% of total foreign population. They were closely followed by Germans (15.2%), immigrants from Portugal (12.7%), France (5.6%),
Serbia (5.3%), Turkey (3.8%), Spain (3.7%), and Austria (2%). Immigrants from Sri Lanka, most of them former Tamil refugees, were the largest group among people
of Asian origin (6.3%). Additionally, the figures from 2012 show that 34.7% of the permanent resident population aged 15 or over in Switzerland, i.e. 2,335,000
persons, had an immigrant background. A third of this population (853,000) held Swiss citizenship. Four fifths of persons with an immigration background were
themselves immigrants (first generation foreigners and native-born and naturalised Swiss citizens), whereas one fifth were born in Switzerland (second
generation foreigners and native-born and naturalised Swiss citizens).
</item 24>

<item 25>
WKDM
WKDM 1380 is a United States ethnic brokered radio station licensed to New York City. The station is owned by Multicultural Broadcasting and airs programming in
Mandarin Chinese, 24 hours a day from Monday to Friday. On the weekends, it broadcasts in Mexican Spanish for a Mexican audience. Its transmitting facility is
located in Carlstadt, New Jersey.
</item 25>

<item 26>
Culture of India
According to the 2011 census, 79.8% of the population of India practice Hinduism. Islam (14.2%), Christianity (2.3%), Sikhism (1.7%), Buddhism (0.7%) and
Jainism (0.4%) are the other major religions followed by the people of India. Many tribal religions, such as Sarnaism, are found in India, though these have
been affected by major religions such as Hinduism, Buddhism, Islam and Christianity. Jainism, Zoroastrianism, Judaism, and the Bahá'í Faith are also influential
but their numbers are smaller. Atheism and agnostics also have visible influence in India, along with a self-ascribed tolerance to other faiths. According to a
study conducted by the Pew Research Centre, India will have world's largest populations of Hindus and Muslims by 2050. India is expected to have about 311
million Muslims making up around 19–20% of the population and yet about 1.3 billion Hindus are projected to live in India comprising around 76% of the
population.
</item 26>

<item 27>
Languages of India
The Eighth Schedule of the Indian Constitution lists 22 languages, which have been referred to as scheduled languages and given recognition, status and official
encouragement. In addition, the Government of India has awarded the distinction of classical language to Kannada, Malayalam, Odia, Sanskrit, Tamil and Telugu.
Classical language status is given to languages which have a rich heritage and independent nature.
</item 27>

<item 28>
100% English
100% English is a Channel 4 television programme shown in November 2006 in the United Kingdom. It looked at the genetic makeup of English people who considered
themselves to be ethnically English and found that while all had an ethnic makeup similar to people of European descent, a minority discovered genetic markers
from North Africa and the Middle East from several generations before they were born. The presenter was Andrew Graham-Dixon. The test results were interpreted
by DNAPrint Genomics, based in Sarasota, Florida, United States.
</item 28>

<item 29>
Richmond, Virginia
As of the census of 2000, there were 197,790 people, 84,549 households, and 43,627 families residing in the city. The population density was 3,292.6 people per
square mile (1,271.3/km²). There were 92,282 housing units at an average density of 1,536.2 per square mile (593.1/km²). The racial makeup of the city was 38.3%
White, 57.2% African American, 0.2% Native American, 1.3% Asian, 0.1% Pacific Islander, 1.5% from other races, and 1.5% from two or more races. Hispanic or
Latino of any race were 2.6% of the population.
</item 29>

<item 30>
2011 Census of India
As per 2011 census, six major faiths - Hindus, Muslims, Christians, Sikhs, Buddhists, Jains make up over 99.4% of India's 1.21 billion population, while`` other
religions, persuasions'' (ORP) count is 8.2 million. Among the ORP faiths, six faiths - 4.957 million - strong Sarnaism, 1.026 million - strong Gond, 506,000 -
strong Sari, Donyi - Polo (302,000) in Arunachal Pradesh, Sanamahism (222,000) in Manipur, Khasi (138,000) in Meghalaya dominate. Maharashtra is having the
highest number of atheists in the country with 9,652 such people, followed by Kerala.
</item 30>

<item 31>
Detroit
While Blacks/African-Americans comprised only 13 percent of Michigan's population in 2010, they made up nearly 82 percent of Detroit's population. The next
largest population groups were Whites, at 10 percent, and Hispanics, at 6 percent. According to the 2010 Census, segregation in Detroit has decreased in
absolute and in relative terms. In the first decade of the 21st century, about two-thirds of the total black population in metropolitan area resided within the
city limits of Detroit. The number of integrated neighborhoods has increased from 100 in 2000 to 204 in 2010. The city has also moved down the ranking, from
number one most segregated to number four. A 2011 op-ed in The New York Times attributed the decreased segregation rating to the overall exodus from the city,
cautioning that these areas may soon become more segregated. This pattern already happened in the 1970s, when apparent integration was actually a precursor to
white flight and resegregation. Over a 60-year period, white flight occurred in the city.
</item 31>

<item 32>
Egypt
Ethnic Egyptians are by far the largest ethnic group in the country, constituting 91% of the total population. Ethnic minorities include the Abazas, Turks,
Greeks, Bedouin Arab tribes living in the eastern deserts and the Sinai Peninsula, the Berber-speaking Siwis (Amazigh) of the Siwa Oasis, and the Nubian
communities clustered along the Nile. There are also tribal Beja communities concentrated in the south-eastern-most corner of the country, and a number of Dom
clans mostly in the Nile Delta and Faiyum who are progressively becoming assimilated as urbanisation increases.
</item 32>

<item 33>
Zhejiang
The predominant religions in Zhejiang are Chinese folk religions, Taoist traditions and Chinese Buddhism. According to surveys conducted in 2007 and 2009,
23.02% of the population believes and is involved in cults of ancestors, while 2.62% of the population identifies as Christian, decreasing from 3.92% in 2004.
The reports didn't give figures for other types of religion; 74.36% of the population may be either irreligious or involved in worship of nature deities,
Buddhism, Confucianism, Taoism, folk religious sects, and small minorities of Muslims.
</item 33>

<item 34>
Nanjing
As in most of eastern China the ethnic makeup of Nanjing is predominantly Han nationality (98.56 percent), with 50 other minority nationalities. In 1999, 77,394
residents belonged to minority nationalities, among which the vast majority (64,832) were Hui nationalities, contributing 83.76 percent to the minority
population. The second and third largest minority groups were Manchu (2,311) and Zhuang (533) nationalities. Most of the minority nationalities resided in
Jianye District, comprising 9.13 percent of the district's population.
</item 34>

<item 35>
Boston
According to a 2014 study by the Pew Research Center, 57% of the population of the city identified themselves as Christians, with 25% professing attendance at a
variety of churches that could be considered Protestant, and 29% professing Roman Catholic beliefs. while 33% claim no religious affiliation. The same study
says that other religions (including Judaism, Buddhism, Islam, and Hinduism) collectively make up about 10% of the population.
</item 35>

<item 36>
Vernacular Press Act
In British India, the Vernacular Press Act (Act of 1878) was enacted to curtail the freedom of the Indian press and prevent the expression of criticism toward
British policies -- notably, the opposition that had grown with the outset of the Second Anglo - Afghan War (1878 -- 80). The act was proposed by Lord Lytton,
then Viceroy of India, and was unanimously passed by the Viceroy's Council on March 14, 1878. The act excluded English - language publications as it was meant
to control seditious writing in 'publications in Oriental languages' everywhere in the country, except for the South. But the British totally discriminated the
Indian Press.
</item 36>

<item 37>
Mali
Although Mali has enjoyed a reasonably good inter-ethnic relationships based on the long history of coexistence, some hereditary servitude and bondage
relationship exist, as well as ethnic tension between settled Songhai and nomadic Tuaregs of the north. Due to a backlash against the northern population after
independence, Mali is now in a situation where both groups complain about discrimination on the part of the other group. This conflict also plays a role in the
continuing Northern Mali conflict where there is a tension between both Tuaregs and the Malian government, and the Tuaregs and radical Islamists who are trying
to establish sharia law.
</item 37>

<item 38>
New Haven, Connecticut
Previous influxes among ethnic groups have been African-Americans in the postwar era, and Irish, Italian and (to a lesser degree) Slavic peoples in the prewar
period.
</item 38>

<item 39>
Myanmar
The Burmese regime has attempted to forcibly expel Rohingya and bring in non-Rohingyas to replace them—this policy has resulted in the expulsion of
approximately half of the 800,000 Rohingya from Burma, while the Rohingya people have been described as "among the world's least wanted" and "one of the world's
most persecuted minorities." But the origin of ‘most persecuted minority’ statement is unclear.
</item 39>

<item 40>
New York City
The city's population in 2010 was 44% white (33.3% non-Hispanic white), 25.5% black (23% non-Hispanic black), 0.7% Native American, and 12.7% Asian. Hispanics
of any race represented 28.6% of the population, while Asians constituted the fastest-growing segment of the city's population between 2000 and 2010; the
non-Hispanic white population declined 3 percent, the smallest recorded decline in decades; and for the first time since the Civil War, the number of blacks
declined over a decade.
</item 40>

<item 41>
Myanmar
According to Pew Research, 7% of the population identifies as Christian; 4% as Muslim; 1% follows traditional animistic beliefs; and 2% follow other religions,
including Mahayana Buddhism, Hinduism, and East Asian religions. However, according to a US State Department's 2010 international religious freedom report,
official statistics are alleged to underestimate the non-Buddhist population. Independent researchers put the Muslim population at 6 to 10% of the
population[citation needed]. Jehovah's Witnesses have been present since 1914 and have about 80 congregations around the country and a branch office in Yangon
publishing in 16 languages. A tiny Jewish community in Rangoon had a synagogue but no resident rabbi to conduct services.
</item 41>

<item 42>
History of India
At the same time it must be noted that overwhelming majority of Muslims in India are Indian natives converted to Islam. This factor also played an important
role in the synthesis of cultures.
</item 42>

<item 43>
New Haven, Connecticut
The U.S. Census Bureau reports a 2010 population of 129,779, with 47,094 households and 25,854 families within the city of New Haven. The population density is
6,859.8 people per square mile (2,648.6/km²). There are 52,941 housing units at an average density of 2,808.5 per square mile (1,084.4/km²). The racial makeup
of the city is 42.6% White, 35.4% African American, 0.5% Native American, 4.6% Asian, 0.1% Pacific Islander, 12.9% from other races, and 3.9% from two or more
races. Hispanic or Latino residents of any race were 27.4% of the population. Non-Hispanic Whites were 31.8% of the population in 2010, down from 69.6% in 1970.
The city's demography is shifting rapidly: New Haven has always been a city of immigrants and currently the Latino population is growing rapidly.
</item 43>

<item 44>
Somalis
While the distribution of Somalis per country in Europe is hard to measure because the Somali community on the continent has grown so quickly in recent years,
an official 2010 estimate reported 108,000 Somalis living in the United Kingdom. Somalis in Britain are largely concentrated in the cities of London, Sheffield,
Bristol, Birmingham, Cardiff, Liverpool, Manchester, Leeds, and Leicester, with London alone accounting for roughly 78% of Britain's Somali population. There
are also significant Somali communities in Sweden: 57,906 (2014); the Netherlands: 37,432 (2014); Norway: 38,413 (2015); Denmark: 18,645 (2014); and Finland:
16,721 (2014).
</item 44>

<item 45>
Vilaiyaadu Mankatha
Four songs were included as bonus tracks to the single release of "Vilaiyaadu Mankatha", all of which were part of earlier soundtracks by Yuvan Shankar Raja and
were marketed by Sony Music Entertainment. The four songs - "Dia Dia Dole" performed by Suchitra for the film "Avan Ivan", "Goa" from the same-titled film
featuring vocals by Krish, Ranjith, Tanvi Shah, Suchitra, Chynk Showtyme and Pav Bundy, "Yogi Yogi Thaan" from "Yogi" sung by Blaaze and Neha Bhasin and the
title track from "Theeradha Vilaiyattu Pillai" rendered by Andrea Jeremiah, Tanvi Shah, Vinaitha and Ranjith - were added in their original composition without
any variation.
</item 45>

<item 46>
Zhejiang
The rapid development of religions in Zhejiang has driven the local committee of ethnic and religious affairs to enact measures to rationalise them in 2014,
variously named "Three Rectifications and One Demolition" operations or "Special Treatment Work on Illegally Constructed Sites of Religious and Folk Religion
Activities" according to the locality. These regulations have led to cases of demolition of churches and folk religion temples, or the removal of crosses from
churches' roofs and spires. An exemplary case was that of the Sanjiang Church.
</item 46>

<item 47>
Thuringia
In July 2013, there were 41,000 non-Germans by citizenship living in Thuringia (1.9% of the population − among the smallest proportions of any state in
Germany). Nevertheless, the number rose from 33,000 in July 2011, an increase of 24% in only two years. About 4% of the population are migrants (including
persons that already received the German citizenship). The biggest groups of foreigners by citizenship are (as of 2012): Russians (3,100), Poles (3,000),
Vietnamese (2,800), Turks (2,100) and Ukrainians (2,000). The amount of foreigners varies between regions: the college towns Erfurt, Jena, Weimar and Ilmenau
have the highest rates, whereas there are almost no migrants living in the most rural smaller municipalities.
</item 47>

<item 48>
Kokkuthoduvai
Kokkuthoduvai or Kokkuththoduvai (pronounced Kokkuth-thodu-vai) is a Town in the Mullaitivu District, Sri Lanka. Some say it translates to
'a-place-where-you-can-touch-the-Egret'. It is located about 30 km South-east of the District capital Mullaitivu. It is a coastal town, located next to Kokkilai
lagoon.
</item 48>

<item 49>
Elk Point, South Dakota
As of the census of 2010, there were 1,963 people, 770 households, and 505 families residing in the city. The population density was 1,443.4 inhabitants per
square mile (557.3/km2). There were 830 housing units at an average density of 610.3 per square mile (235.6/km2). The racial makeup of the city was 97.0% White,
0.3% African American, 0.6% Native American, 0.2% Asian, 0.8% from other races, and 1.2% from two or more races. Hispanic or Latino of any race were 1.5% of the
population.
</item 49>

<item 50>
Plymouth
58.1% of the population described themselves in the 2011 census return as being at least nominally Christian and 0.8% as Muslim with all other religions
represented by less than 0.5% each. The portion of people without a religion is 32.9%; above the national average of 24.7%. 7.1% did not state their religious
belief. Since the 2001 Census, the number of Christians and Jews has decreased (-16% and -7% respectively), while all other religions have increased and
non-religious people have almost doubled in number.
</item 50>
=== END ITEM id=f4036c191f2f14ae ===

=== ITEM id=1e985aa301d44974 ===
Gold sentences and facts:
Sentence 0: In September 2010, Brian May announced in a BBC interview that Sacha Baron Cohen was to play Mercury in a film of the same name. Time commented with approval on his singing ability and visual similarity to Mercury. However, in July 2013, Baron Cohen dropped out of the role due to "creative differences" between him and the surviving band members. In December 2013, it was announced that Ben Whishaw, best known for playing Q in the James Bond film Skyfall, had been chosen to replace Cohen in the role of Mercury. The motion picture is being written by Peter Morgan, who had been nominated for Oscars for his screenplays The Queen and Frost/Nixon. The film, which is being co-produced by Robert De Niro's TriBeCa Productions, will focus on Queen's formative years and the period leading up to the celebrated performance at the 1985 Live Aid concert.
  Fact 0.0: In September 2010, Brian May announced in a BBC interview that Sacha Baron Cohen was to play Mercury in a film of the same name.
  Fact 0.1: Time commented with approval on Sacha Baron Cohen's singing ability.
  Fact 0.2: Time commented with approval on Sacha Baron Cohen's visual similarity to Mercury.
  Fact 0.3: In July 2013, Sacha Baron Cohen dropped out of the role due to 'creative differences' between him and the surviving band members.
  Fact 0.4: In December 2013, it was announced that Ben Whishaw had been chosen to replace Cohen in the role of Mercury.
  Fact 0.5: Ben Whishaw was best known for playing Q in the James Bond film Skyfall.
  Fact 0.6: The film is being written by Peter Morgan.
  Fact 0.7: Peter Morgan had been nominated for Oscars for his screenplays The Queen and Frost/Nixon.
  Fact 0.8: The film is being co-produced by Robert De Niro's TriBeCa Productions.
  Fact 0.9: The film will focus on Queen's formative years and the period leading up to the celebrated performance at the 1985 Live Aid concert.
Sentence 1: The Godfather Part II is a 1974 American crime film produced and directed by Francis Ford Coppola from a screenplay co-written with Mario Puzo, starring Al Pacino and Robert De Niro. Partially based on Puzo's 1969 novel The Godfather, the film is both sequel and prequel to The Godfather, presenting parallel dramas: one picks up the 1958 story of Michael Corleone (Pacino), the new Don of the Corleone crime family, protecting the family business in the aftermath of an attempt on his life; the prequel covers the journey of his father, Vito Corleone (De Niro), from his Sicilian childhood to the founding of his family enterprise in New York City.
  Fact 1.0: The Godfather Part II is a 1974 American crime film produced and directed by Francis Ford Coppola.
  Fact 1.1: The Godfather Part II was written from a screenplay co-written by Francis Ford Coppola and Mario Puzo.
  Fact 1.2: The Godfather Part II stars Al Pacino and Robert De Niro.
  Fact 1.3: The Godfather Part II is partially based on Puzo's 1969 novel The Godfather.
  Fact 1.4: The Godfather Part II is both a sequel and a prequel to The Godfather.
  Fact 1.5: One storyline of The Godfather Part II picks up the 1958 story of Michael Corleone (Pacino), the new Don of the Corleone crime family.
  Fact 1.6: Michael Corleone is protecting the family business in the aftermath of an attempt on his life.
  Fact 1.7: The prequel storyline covers the journey of Michael Corleone's father, Vito Corleone (De Niro).
  Fact 1.8: The prequel storyline covers Vito Corleone's journey from his Sicilian childhood to the founding of his family enterprise in New York City.

Retrieved items:
<item 1>
Nino Rota
Giovanni ``Nino ''Rota (3 December 1911 -- 10 April 1979) was an Italian composer, pianist, conductor and academic who is best known for his film scores,
notably for the films of Federico Fellini and Luchino Visconti. He also composed the music for two of Franco Zeffirelli's Shakespeare films, and for the first
two films of Francis Ford Coppola's Godfather trilogy, receiving the Academy Award for Best Original Score for The Godfather Part II (1974).
</item 1>

<item 2>
Marty McFly
Martin Seamus ``Marty ''McFly is a fictional character and the main protagonist of the Back to the Future trilogy. He is portrayed by actor Michael J. Fox.
Marty also appears in the animated series, where he was voiced by David Kaufman. In the videogame by Telltale Games, he is voiced by A.J. Locascio; in addition,
Fox voiced Marty's future counterparts at the end of the game. In 2008, Marty McFly was selected by Empire magazine as the 12th Greatest Movie Character of All
Time.
</item 2>

<item 3>
Gary Oldman
He also played a lead role in Catherine Hardwicke's Red Riding Hood. Oldman voiced the role of villain Lord Shen and was nominated for an Annie Award for his
performance in Kung Fu Panda 2.
</item 3>

<item 4>
Robert Englund
Robert Barton Englund (born June 6, 1947) is an American actor, voice actor, singer, and director, best known for playing the infamous serial killer Freddy
Krueger in the Nightmare on Elm Street film series. He received a Saturn Award nomination for Best Supporting Actor for A Nightmare on Elm Street 3: Dream
Warriors in 1987 and A Nightmare on Elm Street 4: The Dream Master in 1988. Englund is a classically trained actor.
</item 4>

<item 5>
Once Upon a Time in Venice
Bruce Willis as Steve Ford, a Los Angeles private detective whose dog is stolen by a gang. Jason Momoa as Spyder, a drug lord who forces Steve to do some jobs
for the safety of his dog. John Goodman as Dave Phillips, Steve's best friend. Thomas Middleditch as John, an assistant in his operation to Steve. Famke Janssen
as Katey Ford, Steve's sister - in - law. Adam Goldberg as Lou the Jew, a real estate developer Elisabeth Röhm as Anne Phillips, Dave's ex Stephanie Sigman as
Lupe, Spyder's girlfriend. Wood Harris as Prince Christopher McDonald as Mr. Carter Adrian Martinez as Tino, the owner of a local pizza store who wants to help
Steve. Kal Penn as Rajeesh, a grocery store clerk. Ken Davitian as Yuri Victor Ortiz as Chewy Emily Robinson as Taylor Ralph Garman as Bum Ron Funches as Mocha
Jessica Gomes as Nola
</item 5>

<item 6>
Al Viola
Alfred Viola (June 16, 1919 – February 21, 2007) was an American jazz guitarist who worked with Frank Sinatra for 25 years and also played the mandolin on the
soundtrack of the film "The Godfather."
</item 6>

<item 7>
Freddie Stroma
Frederic Wilhelm C.J. Sjöström (born 8 January 1987), known professionally as Freddie Stroma, is a British actor and model, best known for playing Cormac
McLaggen in the Harry Potter film series and Luke in the 2011 musical comedy film A Cinderella Story: Once Upon a Song. He starred as Adam Cromwell on the
dramedy series Unreal, which premiered on Lifetime in June 2015. He starred as Brit Vayner in the 2016 Michael Bay war film, 13 Hours: The Secret Soldiers of
Benghazi. In 2016, he played H.G. Wells in the ABC series, Time After Time.
</item 7>

<item 8>
Father Brown, Detective
Father Brown, Detective is a 1934 American mystery film directed by Edward Sedgwick and starring Walter Connolly, Paul Lukas and Gertrude Michael. It is based
on the Father Brown story "The Blue Cross" by G.K. Chesterton, a story which also informed the 1954 film "Father Brown" with Alec Guinness and Peter Finch.
</item 8>

<item 9>
Dirty Dancing
"Dirty Dancing" is based in large part on screenwriter Eleanor Bergstein's own childhood: she is the younger daughter of a Jewish doctor from New York and had
spent summers with her family in the Catskills where she participated in "Dirty Dancing" competitions; she was also nicknamed "Baby" herself as a girl. In 1980,
Bergstein wrote a screenplay for the Michael Douglas film, "It's My Turn", however the producers cut an erotic dancing scene from the script, prompting her to
conceive a new story that took inspiration from her youth dance competitions. In 1984, she pitched the idea to MGM executive Eileen Miselle, who liked it and
teamed Bergstein with producer Linda Gottlieb. They set the film in 1963, with the character of Baby based on Bergstein's own life and the character of Johnny
based on the stories of Michael Terrace, a dance instructor whom Bergstein met in the Catskills in 1985 while she was researching the story. She finished the
script in November 1985, but management changes at MGM put the script into turnaround, or limbo.
</item 9>

<item 10>
Il figlioccio del padrino
Il figlioccio del padrino ("The Godson of the Godfather") is a 1973 Italian comedy film directed by Mariano Laurenti. A parody of "The Godfather", it was mainly
shot in Acireale. The film got a good commercial success, grossing about 500 million lire.
</item 10>

<item 11>
French Connection II
French Connection II is a 1975 action thriller film starring Gene Hackman and directed by John Frankenheimer. It is a fictional sequel to the initially true
story of the 1971 Academy Award winning picture "The French Connection". The film expands on the central character of Det. Jimmy "Popeye" Doyle who travels to
Marseille, France where he is attempting to track down French drug-dealer Alain Charnier, who escaped at the end of the first film. Hackman won an Academy Award
for Best Actor for the original "The French Connection" and he and Fernando Rey are the only returning cast members.
</item 11>

<item 12>
Queen (band)
In September 2010, Brian May announced in a BBC interview that Sacha Baron Cohen was to play Mercury in a film of the same name. Time commented with approval on
his singing ability and visual similarity to Mercury. However, in July 2013, Baron Cohen dropped out of the role due to "creative differences" between him and
the surviving band members. In December 2013, it was announced that Ben Whishaw, best known for playing Q in the James Bond film Skyfall, had been chosen to
replace Cohen in the role of Mercury. The motion picture is being written by Peter Morgan, who had been nominated for Oscars for his screenplays The Queen and
Frost/Nixon. The film, which is being co-produced by Robert De Niro's TriBeCa Productions, will focus on Queen's formative years and the period leading up to
the celebrated performance at the 1985 Live Aid concert.
</item 12>

<item 13>
Dominic Toretto
In The Fate of the Furious, Dom has betrayed his family and friends at the behest of a mysterious, seductive woman known as Cipher. After betraying his team to
steal an EMP device they were assigned to recover, it is revealed that Cipher -- the true mastermind behind both the attempted creation of the Nightshade device
in Fast & Furious 6 and also the near - theft of the God's Eye hacking device in Furious 7 -- has captured Elena and Dom's previously - unknown son, using them
as blackmail tools to ensure Dom's cooperation. Despite Cipher's dismissal of Dom's views on family and her access to multiple surveillance systems, Dom manages
to use his contacts to pass on a message to Magdalene Shaw, the mother of Deckard and Owen Shaw, allowing her to retrieve her sons and send them aboard Cipher's
plane via a tracking device slipped into Dom's necklace. Once the Shaws retrieve his son -- as Elena having been killed earlier for Cipher to make a point to
Dom -- Dom rejoins his team and destroys a Russian nuclear submarine Cipher was attempting to steal. Although Cipher escapes, Dom vows to protect his new son,
naming the boy Brian after his brother - in - law and best friend.
</item 13>

<item 14>
Mike Medavoy
Morris Mike Medavoy (born January 21, 1941) is an American film producer and executive, co-founder of Orion Pictures (1978), former chairman of TriStar
Pictures, former head of production for United Artists (1974–1978) and current chairman and CEO of Phoenix Pictures.
</item 14>

<item 15>
God's House (film)
The film follows Norman H. Gershman, an American photographer as he travels to Albania, a mostly Muslim country, interviewing and photographing families who
rescued Jews during World War II. Along the way Gershman meets Rexhep Hoxha, a Muslim shopkeeper. Rexhep seeks to fulfill a promise made by his father to the
Jewish family they sheltered during Nazi occupation. With Gershman's help, Rexhep embarks on a journey across cultural and religious divides to return a set of
mysterious books written in Hebrew to the original owners. On his quest, Rexhep discovers the unknown story of his father’s astonishing act of bravery and
selflessness.
</item 15>

<item 16>
Pizza Man
Pizza Man is a 1991 comedy film starring Bill Maher and Annabelle Gurwitch; written and directed by J.F. Lawton who was credited in the film as J.D. Athens. The
film received a PG-13 rating by the MPAA.
</item 16>

<item 17>
John Cazale
John Holland Cazale (/ kəˈzeɪl /; Italian pronunciation: (kaˈdzaːle); August 12, 1935 -- March 13, 1978) was an American actor. He appeared in five films over a
period of six years, all of which were nominated for the Academy Award for Best Picture: The Godfather, The Conversation, The Godfather Part II, Dog Day
Afternoon, and The Deer Hunter. He appeared in archival footage in The Godfather Part III, also nominated for Best Picture, making him the only actor to have
this multi-film distinction. From his start as a theater actor, he became one of Hollywood's premier character actors, starting with his role as the doomed,
weak - minded Fredo Corleone opposite longtime friend Al Pacino in Francis Ford Coppola's film The Godfather and its 1974 sequel. Cazale chose to continue
acting despite being diagnosed with lung cancer. He died in New York City on March 13, 1978, shortly after completing his role in The Deer Hunter.
</item 17>

<item 18>
Magnus Fiennes
Magnus Fiennes was born in Suffolk, England in 1965, a son of photographer Mark Fiennes and novelist Jennifer Lash. He married Maya Docik in 1995, and they have
two daughters. One of six siblings, he is brother to actors Ralph Fiennes and Joseph Fiennes, and film makers Sophie Fiennes and Martha Fiennes. Another
brother, Jacob, is a conservationist. His foster brother, Michael Emery, is an archaeologist.
</item 18>

<item 19>
The Bodyguard (1992 film)
Frank, Rachel, Rachel's driver Henry (Christopher Birt), Rachel's son Fletcher (DeVaughn Nixon), and her sister Nicki (Michele Lamar Richards) then travel to a
large lakefront cabin in the mountains, the home of Frank's father, Herb (Ralph Waite). The next day, Fletcher is almost killed when a bomb explodes inside the
boat he rode moments before. After finding footprints around the cabin and sabotaged automobiles, Frank realizes that Rachel's stalker has followed them. After
securing the house for the night, Frank learns that Rachel's obsessive stalker and the person trying to kill her are not the same person. Angry and drunk, Nicki
admits that during a drug - induced fit of jealousy she hired a hitman to kill Rachel, but that the letters from the stalker came before that. However, she can
not call it off because she does not know the killer's identity.
</item 19>

<item 20>
Play the Game (song)
"Play the Game" is a song by British rock band Queen, written by Freddie Mercury. It is the first track on the first side of their 1980 album "The Game". It
also appears on their "Greatest Hits" album. The single was a hit in the UK, reaching #14 in the charts, and in the US it peaked at #42.
</item 20>

<item 21>
Francis I of France
He was a recurring character in the Showtime series The Tudors, opposite Jonathan Rhys Meyers as Henry VIII and Natalie Dormer as Anne Boleyn. Francis is played
by French actor, Emmanuel Leconte.
</item 21>

<item 22>
Moonraker (film)
At the Rio de Janeiro location, many months later, Roger Moore arrived several days later than scheduled for shooting due to recurrent health problems and an
attack of kidney stones that he had suffered while in France. After arriving in Rio de Janeiro, Moore was immediately whisked off the plane and went straight to
hair and make - up work, before reboarding the plane, to film the sequence with him arriving as James Bond in the film. Sugarloaf Mountain was a prominent
location in the film, and during filming of the cable car sequence in which Bond and Goodhead are attacked by Jaws during mid-air transportation high above Rio
de Janeiro, the stuntman Richard Graydon slipped and narrowly avoided falling to his death. For the scene in which Jaws bites into the steel tramway cable with
his teeth, the cable was actually made of liquorice, although Richard Kiel was still required to use his steel dentures.
</item 22>

<item 23>
Queen (band)
Before forming Queen, Brian May and Roger Taylor had played together in a band named Smile. Freddie Mercury (then known by his birth name of Farrokh "Freddie"
Bulsara) was a fan of Smile and encouraged them to experiment with more elaborate stage and recording techniques. Mercury joined the band in 1970, suggested
"Queen" as a new band name, and adopted his familiar stage name. John Deacon was recruited prior to recording their eponymous debut album in 1973. Queen first
charted in the UK with their second album, Queen II, in 1974, but it was the release of Sheer Heart Attack later that year and A Night at the Opera in 1975
which brought them international success. The latter featured "Bohemian Rhapsody", which stayed at number one in the UK for nine weeks and popularised the music
video. Their 1977 album, News of the World, contained "We Will Rock You" and "We Are the Champions", which have become anthems at sporting events. By the early
1980s, Queen were one of the biggest stadium rock bands in the world.
</item 23>

<item 24>
Vito Corleone
Vito Andolini Corleone is a fictional character in Mario Puzo's novel "The Godfather" and in the first two of Francis Ford Coppola's film trilogy. He is
portrayed by Marlon Brando in "The Godfather" and then, as a young man, by Robert De Niro in "The Godfather Part II". He is an orphaned Sicilian immigrant who
builds a Mafia empire. Upon his death, Michael, his youngest son, succeeds him as the don of the Corleone crime family.
</item 24>

<item 25>
Roy Dotrice
Roy Dotrice, OBE (born 26 May 1923) is a British actor known for his Tony Award - winning Broadway performance in the revival of A Moon for the Misbegotten.
Film audiences know him best for his role as Leopold Mozart in the Oscar - winning film Amadeus. He is also known for narrating the audio book versions of the A
Song of Ice and Fire series.
</item 25>

<item 26>
Shrek
Mike Myers as Shrek Eddie Murphy as Donkey Cameron Diaz as Princess Fiona John Lithgow as Lord Farquaad Vincent Cassel as ``Monsieur ''Robin Hood Conrad Vernon
as Gingerbread Man Chris Miller as Geppetto / Magic Mirror Cody Cameron as Pinocchio / The Three Little Pigs Simon J. Smith as Three Blind Mice Christopher
Knights as Three Blind Mice and Thelonius Aron Warner as Big Bad Wolf Jim Cummings as Captain of the Guards Kathleen Freeman as Old Woman (Donkey's ex-owner)
Andrew Adamson as Duloc Mascot (a man dressed in a suit that looks like Lord Farquaad) Bobby Block as Baby Bear from the Three Bears Michael Galasso as Peter
Pan Elisa Gabrielli as additional voices
</item 26>

<item 27>
Proud Mary (film)
Mary is a successful hitwoman working for an organized crime family in Boston. However, her life is completely shifted when she meets a young boy whose path she
crosses when a professional hit goes wrong and she leaves the boy orphaned.
</item 27>

<item 28>
Tom Hagen
Thomas ``Tom ''Hagen is a fictional character in Mario Puzo's novel Godfather and Francis Ford Coppola's films The Godfather and The Godfather Part II. He is
portrayed by Robert Duvall in the films.
</item 28>

<item 29>
Father of the Bride (1950 film)
Father of the Bride is a 1950 American comedy film directed by Vincente Minnelli, about a man trying to cope with preparations for his daughter's upcoming
wedding. The movie stars Spencer Tracy in the titular role, Joan Bennett, Elizabeth Taylor, Don Taylor, Billie Burke, and Leo G. Carroll. It was adapted by
Frances Goodrich and Albert Hackett from the novel by Edward Streeter. Father of the Bride was nominated for Academy Awards for Best Actor in a Leading Role,
Best Picture and Best Writing, Screenplay.
</item 29>

<item 30>
Father of Frankenstein
Father of Frankenstein is a 1995 novel by Christopher Bram which speculates on the last days of the life of film director James Whale. Whale directed such
groundbreaking works as the 1931 "Frankenstein" and 1933's "The Invisible Man" and was a pioneer in the horror film genre.
</item 30>

<item 31>
Banquo
Lord Banquo , the Thane of Lochaber, is a character in William Shakespeare's 1606 play "Macbeth". In the play, he is at first an ally to Macbeth (both are
generals in the King's army) and they meet the Three Witches together. After prophesying that Macbeth will become king, the witches tell Banquo that he will not
be king himself, but that his descendants will be. Later, Macbeth in his lust for power sees Banquo as a threat and has him murdered by two hired assassins;
Banquo's son, Fleance, escapes. Banquo's ghost returns in a later scene, causing Macbeth to react with alarm during a public feast.
</item 31>

<item 32>
Banquo
Lord Banquo / ˈbæŋkwoʊ /, the Thane of Lochaber, is a character in William Shakespeare's 1606 play Macbeth. In the play, he is at first an ally to Macbeth (both
are generals in the King's army) and they meet the Three Witches together. After prophesying that Macbeth will become king, the witches tell Banquo that he will
not be king himself, but that his descendants will be. Later, Macbeth in his lust for power sees Banquo as a threat and has him murdered by two hired assassins;
Banquo's son, Fleance, escapes. Banquo's ghost returns in a later scene (Banquet Scene), causing Macbeth to react with alarm during a public feast.
</item 32>

<item 33>
Gregory La Cava
Gregory La Cava (March 10, 1892 – March 1, 1952) was an American film director of Italian descent best known for his films of the 1930s, including "My Man
Godfrey" and "Stage Door", which earned him nominations for Academy Award for Best Director.
</item 33>

<item 34>
James Remar
William James Remar (born December 31, 1953), is an American actor and voice actor. He played Richard, the on - off tycoon boyfriend of Kim Cattrall's character
in Sex and the City, Ajax in The Warriors (1979), homicidal maniac Albert Ganz in the thriller 48 Hrs. (1982), gangster Dutch Schultz in The Cotton Club (1984),
Lord Raiden in Mortal Kombat: Annihilation (1997), Giuseppe Salvatore in The CW TV series The Vampire Diaries, Jack Duff in Miracle on 34th Street (1994), and
Harry Morgan in the Showtime TV series Dexter. Since 2009, he has done voiceover work in ads for Lexus luxury cars. James Remar also studied acting at The
Neighborhood Playhouse School of the Theatre in New York City.
</item 34>

<item 35>
Gary Oldman
In 2004, Oldman returned to prominence when he landed a significant role in the Harry Potter film series, playing Harry Potter's godfather Sirius Black. The
following year, he starred as James Gordon in Christopher Nolan's commercially and critically successful Batman Begins, a role that he reprised in the even more
successful sequel The Dark Knight (2008) and once more in the conclusion, The Dark Knight Rises (2012). Prominent film critic Mark Kermode, in reviewing The
Dark Knight, downplayed claims that Heath Ledger's Joker was the highlight of the film, saying, ``the best performance in the film, by a mile, is Gary
Oldman's... it would be lovely to see him get a (n Academy Award) nomination because actually, he's the guy who gets kind of overlooked in all of this. ''Oldman
co-starred with Jim Carrey in the 2009 version of A Christmas Carol in which Oldman played three roles. He had a starring role in David Goyer's supernatural
thriller The Unborn, released in 2009. In 2010, Oldman co-starred with Denzel Washington in The Book of Eli.
</item 35>

<item 36>
The Omen
Released theatrically by 20th Century Fox in June 1976, "The Omen" received acclaim from critics and was a commercial success, grossing over $60 million at the
box office and becoming one of the highest-grossing films of 1976. The film earned two Oscar nominations, and won for Best Original Score for Jerry Goldsmith,
his only Oscar win. A scene from the film appeared at #16 on Bravo's The 100 Scariest Movie Moments. The film spawned a franchise, starting with "", released
two years later, and followed by a third installment, "", in 1981. A remake was released in 2006.
</item 36>

<item 37>
Fred Gwynne
Fred Gwynne's performance as Jud Crandall in Pet Sematary was based on author Stephen King himself, who is only an inch shorter than the actor, and uses a
similarly thick Maine dialect. Gwynne also had roles in the movies Simon, On the Waterfront, So Fine, Disorganized Crime, The Cotton Club, Captains Courageous,
The Secret of My Success, Water, Ironweed, Fatal Attraction and The Boy Who Could Fly. Despite his misgiving about having been typecast, he also agreed to
reprise the role of Herman Munster for the 1981 TV reunion movie The Munsters' Revenge. Gwynne played Judge Chamberlain Haller in his last film, the 1992 comedy
My Cousin Vinny. As a Yale Law School - educated judge in the film, he used a Southern accent in his verbal sparring with Joe Pesci's character, Vincent ``Vinny
''Gambini.
</item 37>

<item 38>
Banquo
Lord Banquo / ˈbæŋkwoʊ /, the Thane of Lochaber, is a character in William Shakespeare's 1606 play Macbeth. In the play, he is at first an ally to Macbeth (both
are generals in the King's army) and they meet the Three Witches together. After prophesying that Macbeth will become king, the witches tell Banquo that he will
not be king himself, but that his descendants will be. Later, Macbeth in his lust for power sees Banquo as a threat and has him murdered; Banquo's son, Fleance,
escapes. Banquo's ghost returns in a later scene, causing Macbeth to react with alarm during a public feast.
</item 38>

<item 39>
Million Dollar Baby
Clint Eastwood as Frankie Dunn, a gruff but well - meaning elderly boxing trainer. Hilary Swank as Mary Margaret ``Maggie ''Fitzgerald, a determined, aspiring
boxer trained up by Frankie Dunn. Morgan Freeman as Eddie`` Scrap - Iron'' Dupris, Dunn's gym assistant; an elderly former boxer, he was blinded in one eye in
his 109th, and last, fight. Jay Baruchel as Dangerous Dillard Fighting Flippo Bam - Bam Barch or ``Danger '', a simple - minded would - be boxer. Mike Colter
as`` Big'' Willie Little, a boxer whom Dunn has trained for years. Lucia Rijker as Billie ``The Blue Bear ''Osterman, a vicious, ex-prostitute boxer. Brían F.
O'Byrne as Father Horvak, the priest of the church which Dunn attends, who can not stand Dunn. Anthony Mackie as Shawrelle Berry, an overzealous boxer and
frequent tenant of Dunn's gym. Margo Martindale as Earline Fitzgerald, Maggie's selfish mother.
</item 39>

<item 40>
The Godfather Part II
The Godfather Part II is a 1974 American crime film produced and directed by Francis Ford Coppola from a screenplay co-written with Mario Puzo, starring Al
Pacino and Robert De Niro. Partially based on Puzo's 1969 novel The Godfather, the film is both sequel and prequel to The Godfather, presenting parallel dramas:
one picks up the 1958 story of Michael Corleone (Pacino), the new Don of the Corleone crime family, protecting the family business in the aftermath of an
attempt on his life; the prequel covers the journey of his father, Vito Corleone (De Niro), from his Sicilian childhood to the founding of his family enterprise
in New York City.
</item 40>

<item 41>
A Letter to Freddy Buache
A Letter to Freddy Buache () is a 1982 French short documentary film directed by Jean-Luc Godard and addressed to the Swiss film critic Freddy Buache. It was
screened in the Un Certain Regard section at the 1982 Cannes Film Festival.
</item 41>

<item 42>
I Was Born to Love You (song)
``I Was Born to Love You ''Single by Freddie Mercury from the album Mr. Bad Guy B - side`` Stop All the Fighting'' Released 8 April 1985 Format 7 ''single
Recorded 1984 Musicland Studios, Munich Genre Pop rock, disco Length 3: 37 (7'' and album version) 7: 03 (12 ''extended version) Label CBS Songwriter (s)
Freddie Mercury Producer (s) Freddie Mercury and Reinhold Mack Freddie Mercury singles chronology ``Love Kills'' (1984)`` I Was Born to Love You ''(1985) ``Made
in Heaven'' (1985)`` Love Kills ''(1984) ``I Was Born to Love You'' (1985)`` Made in Heaven ''(1985)
</item 42>

<item 43>
Marni Nixon
In 1956, she worked closely with Deborah Kerr to supply the star's singing voice for the film version of Rodgers and Hammerstein's The King and I and the next
year she again worked with Kerr to dub her voice in An Affair to Remember. That year, she also sang for Sophia Loren in Boy on a Dolphin. In 1960, she dubbed
Janet Leigh's voice in Pepe and had an on - screen chorus role in Can - Can. In 1961's West Side Story, the studio kept her work on the film (as the singing
voice of Natalie Wood's Maria) a secret from the actress, and Nixon also dubbed Rita Moreno's singing in the film's ``Tonight ''quintet. She asked the film's
producers for, but did not receive, any direct royalties from her work on the film, but Leonard Bernstein contractually gave her 1 / 4 of one percent of his
personal royalties from it. In 1962, she also sang Wood's high notes in Gypsy.
</item 43>

<item 44>
Robert M. Young (director)
Robert Milton Young, usually known as Robert M. Young (born November 22, 1924 in New York City, New York), is an American multi-award-winning screenwriter,
director, cinematographer and producer. In 1985 he was a member of the jury at the 14th Moscow International Film Festival. He has frequently cast Edward James
Olmos in his movies, directing him in "Alambrista!" (1977), "The Ballad of Gregorio Cortez" (1982), "Saving Grace" (1986), "Triumph of the Spirit" (1989),
"Talent for the Game" (1991), "Roosters" (1993), "Slave of Dreams" (1995) and "Caught" (1996). He produced Olmos's directorial debut, "American Me" (1992).
</item 44>

<item 45>
Lenny Montana
Lenny Montana (born Leonardo Passafaro; March 13, 1926 -- May 12, 1992) was an American actor who played the role of feared hitman Luca Brasi in The Godfather.
Prior to becoming an actor, he had a successful career as a professional wrestler as well as an enforcer for the Colombo family.
</item 45>

<item 46>
Seven Slaves Against the World
Seven Slaves Against the World (Italian: "Gli schiavi più forti del mondo"; also known as Seven Slaves Against Rome) is a 1964 Italian sword-and-sandal
adventure film, directed by Michele Lupo, produced by Elio Scardamaglia, written by Lupo and Roberto Gianviti and starring Roger Browne, Gordon Mitchell and
Arnaldo Fabrizio. First released in Italy in 1964, it premiered in New York City, United States on August 18, 1965.
</item 46>

<item 47>
Casablanca (film)
Dooley Wilson as Sam. He was one of the few American - born members of the cast. A drummer, he had to fake playing the piano. Even after shooting had been
completed, producer Wallis considered dubbing over Wilson's voice for the songs. He had originally considered changing the character to a woman and casting
singers Hazel Scott, Lena Horne, or Ella Fitzgerald.
</item 47>

<item 48>
Marcel Bozzuffi
Marcel Bozzuffi (28 October 19281 February 1988) was a French film actor, perhaps best remembered for his role as a brutal hitman in the Oscar-winning American
film "The French Connection". In 1963, he married French actress Françoise Fabian.
</item 48>

<item 49>
The Fate of the Furious
Tego Calderón and Don Omar reprise their roles from previous films as Tego Leo and Rico Santos, former members of Dom's team from the Dominican Republic and Rio
de Janeiro, respectively. Luke Evans reprises his role from Fast & Furious 6 (2013) as Owen Shaw, Deckard's younger brother and a former Special Air Service
(SAS) soldier who formerly opposed Dom's team in Europe, and who helps his brother in rescuing Dom's son. Kristofer Hivju appears as Connor Rhodes, Cipher's
enforcer and right - hand man. Helen Mirren makes an uncredited cameo appearance as Magdalene Shaw, the mother of Deckard and Owen Shaw.
</item 49>

<item 50>
Al Neri
Albert ``Al ''Neri is a fictional character appearing in Mario Puzo's novel The Godfather and Francis Ford Coppola's trilogy of films based on it. In all three
motion pictures, he is portrayed by actor Richard Bright. He functions as Michael Corleone's personal enforcer and assassin.
</item 50>
=== END ITEM id=1e985aa301d44974 ===
