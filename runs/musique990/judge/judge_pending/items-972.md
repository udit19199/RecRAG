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

=== ITEM id=5b655559fc4861a8 ===
Gold sentences and facts:
Sentence 0: Aleksandar "Saša" Petrović (14 January 1929 – 20 August 1994) was a French-born acclaimed Serbian and Yugoslav film director who was one of the leading European directors in the 1960s and one of the major figures of the Yugoslav Black Wave. Two of his films were nominated for the Academy Award for Best Foreign Language Film: "Three" in 1966 and "I Even Met Happy Gypsies" ("Feather Gatherers") in 1967. The latter (original title "Skupljaci perja") was the first movie that presented the existence of Gypsies in society and everyday life; it was also the first full-feature film where Gypsies spoke their own language, Roma. Most roles were interpreted by real Gypsies; this was their movie. "As a child, I observed them and saw in these people faith and irrationality," said Petrović "I Even Met Happy Gypsies" won the FIPRESCI Prize and the Grand Prize of the Jury at the Cannes Film Festival; it also received a nomination for a Golden Globe. In 1967 Petrović was a member of the jury at the 17th Berlin International Film Festival.
  Fact 0.0: Aleksandar 'Saša' Petrović was born on 14 January 1929.
  Fact 0.1: Aleksandar 'Saša' Petrović died on 20 August 1994.
  Fact 0.2: Aleksandar 'Saša' Petrović was French-born.
  Fact 0.3: Aleksandar 'Saša' Petrović was an acclaimed Serbian and Yugoslav film director.
  Fact 0.4: Aleksandar 'Saša' Petrović was one of the leading European directors in the 1960s.
  Fact 0.5: Aleksandar 'Saša' Petrović was one of the major figures of the Yugoslav Black Wave.
  Fact 0.6: Two of Aleksandar 'Saša' Petrović's films were nominated for the Academy Award for Best Foreign Language Film.
  Fact 0.7: The film 'Three' was nominated for the Academy Award for Best Foreign Language Film in 1966.
  Fact 0.8: The film 'I Even Met Happy Gypsies' ('Feather Gatherers') was nominated for the Academy Award for Best Foreign Language Film in 1967.
  Fact 0.9: The original title of 'I Even Met Happy Gypsies' is 'Skupljaci perja'.
  Fact 0.10: 'I Even Met Happy Gypsies' was the first movie that presented the existence of Gypsies in society and everyday life.
  Fact 0.11: 'I Even Met Happy Gypsies' was the first full-feature film where Gypsies spoke their own language, Roma.
  Fact 0.12: Most roles in 'I Even Met Happy Gypsies' were interpreted by real Gypsies.
  Fact 0.13: 'I Even Met Happy Gypsies' was the Gypsies' own movie.
  Fact 0.14: Petrović said: 'As a child, I observed them and saw in these people faith and irrationality.'
  Fact 0.15: 'I Even Met Happy Gypsies' won the FIPRESCI Prize.
  Fact 0.16: 'I Even Met Happy Gypsies' won the Grand Prize of the Jury at the Cannes Film Festival.
  Fact 0.17: 'I Even Met Happy Gypsies' received a nomination for a Golden Globe.
  Fact 0.18: In 1967, Aleksandar 'Saša' Petrović was a member of the jury at the 17th Berlin International Film Festival.
Sentence 1: Serbian (српски / srpski, pronounced [sr̩̂pskiː]) is the standardized variety of the Serbo-Croatian language mainly used by Serbs. It is the official language of Serbia, co-official in the territory of Kosovo, and one of the three official languages of Bosnia and Herzegovina. In addition, it is a recognized minority language in Montenegro, where it is spoken by the relative majority of the population, as well as in Croatia, North Macedonia, Romania, Hungary, Slovakia, and the Czech Republic.
  Fact 1.0: Serbian is the standardized variety of the Serbo-Croatian language mainly used by Serbs.
  Fact 1.1: Serbian is the official language of Serbia.
  Fact 1.2: Serbian is co-official in the territory of Kosovo.
  Fact 1.3: Serbian is one of the three official languages of Bosnia and Herzegovina.
  Fact 1.4: Serbian is a recognized minority language in Montenegro, where it is spoken by the relative majority of the population.
  Fact 1.5: Serbian is a recognized minority language in Croatia, North Macedonia, Romania, Hungary, Slovakia, and the Czech Republic.
Sentence 2: Group Portrait with a Lady () is a 1977 German-French drama film directed by Aleksandar Petrović. It was entered into the 1977 Cannes Film Festival. It is based on the novel of the same name.
  Fact 2.0: Group Portrait with a Lady is a 1977 German-French drama film.
  Fact 2.1: Group Portrait with a Lady was directed by Aleksandar Petrović.
  Fact 2.2: Group Portrait with a Lady was entered into the 1977 Cannes Film Festival.
  Fact 2.3: Group Portrait with a Lady is based on the novel of the same name.
Sentence 3: Federal Republic of Yugoslavia, formed as a joint state by only Montenegro and Serbia after the breakup of Yugoslavia, from 1992–2002 (due to UN ban allowed to compete as Independent Olympic Participants at the 1992 Summer Olympics and was not allowed to compete at 1994 Winter Olympics)Two of the successor nations (Croatia and Slovenia) began to compete as independent teams at the Olympics starting at the 1992 Winter Games and Bosnia and Herzegovina at the 1992 Summer Games and as of the 2008 Summer Olympics, all six successor nations, former socialist republics, have participated independently. Kosovo, a former autonomous province, made its Olympic debut as an independent national team at the 2016 Summer Olympics.
  Fact 3.0: The Federal Republic of Yugoslavia was formed as a joint state by only Montenegro and Serbia after the breakup of Yugoslavia, from 1992–2002.
  Fact 3.1: Due to a UN ban, the Federal Republic of Yugoslavia was allowed to compete as Independent Olympic Participants at the 1992 Summer Olympics.
  Fact 3.2: The Federal Republic of Yugoslavia was not allowed to compete at the 1994 Winter Olympics.
  Fact 3.3: Croatia and Slovenia began to compete as independent teams at the Olympics starting at the 1992 Winter Games.
  Fact 3.4: Bosnia and Herzegovina began to compete as an independent team at the 1992 Summer Games.
  Fact 3.5: As of the 2008 Summer Olympics, all six successor nations, former socialist republics, have participated independently.
  Fact 3.6: Kosovo, a former autonomous province, made its Olympic debut as an independent national team at the 2016 Summer Olympics.

Retrieved items:
<item 1>
History of Latvia
Seven months later, the Soviet foreign minister Vyacheslav Molotov accused the Baltic states of conspiracy against the Soviet Union. On June 16, 1940,
threatening an invasion, Soviet Union issued an ultimatum demanding that the government be replaced and that an unlimited number of Soviet troops be admitted.
Knowing that the Red Army had entered Lithuania a day before, that its troops were massed along the eastern border and mindful of the Soviet military bases in
Western Latvia, the government acceded to the demands, and Soviet troops occupied the country on June 17. Staged elections were held July 14 -- 15, 1940, whose
results were announced in Moscow 12 hours before the polls closed; Soviet documents show the election results were forged. The newly elected ``People's Assembly
''declared Latvia a Socialist Soviet Republic and applied for admission into the Soviet Union on July 21. Latvia was incorporated into the Soviet Union on
August 5, 1940. Latvian diplomatic service continued to function in exile while the republic was under the Soviet control.
</item 1>

<item 2>
Great power
Over time, the relative power of these five nations fluctuated, which by the dawn of the 20th century had served to create an entirely different balance of
power. Some, such as the United Kingdom and Prussia (as the founder of the newly formed German state), experienced continued economic growth and political
power. Others, such as Russia and Austria-Hungary, stagnated. At the same time, other states were emerging and expanding in power, largely through the process
of industrialization. These countries seeking to attain great power status were: Italy after the Risorgimento, Japan after the Meiji Restoration, and the United
States after its civil war. By the dawn of the 20th century, the balance of world power had changed substantially since the Congress of Vienna. The Eight-Nation
Alliance was a belligerent alliance of eight nations against the Boxer Rebellion in China. It formed in 1900 and consisted of the five Congress powers plus
Italy, Japan, and the United States, representing the great powers at the beginning of 20th century.
</item 2>

<item 3>
LeBron James
Basketball (2001 -- 2003) Stats at NBA.com Stats at Basketball-Reference.com Medals (hide) Men's basketball Representing the United States Olympic Games 2008
Beijing Team 2012 London Team 2004 Athens Team FIBA World Championship 2006 Japan FIBA Americas Championship 2007 Las Vegas
</item 3>

<item 4>
1994 FIFA World Cup
Brazil won the tournament after beating Italy 3 -- 2 in a penalty shootout at the Rose Bowl in Pasadena, California near Los Angeles, after the game had ended 0
-- 0 after extra time. It was the first World Cup final to be decided on penalties. The victory made Brazil the first nation to win four World Cup titles.
Greece, Nigeria and Saudi Arabia made their first appearances at the tournament, as did Russia, following the breakup of the Soviet Union. A united Germany team
took part in the tournament, as the country was reunified in 1990, a few months after West Germany's victory in the 1990 World Cup.
</item 4>

<item 5>
Table tennis at the 2012 Summer Olympics – Men's singles
The men's singles table tennis event was part of the table tennis programme at the 2012 Summer Olympics in London. The event took place from Saturday 28 July to
Thursday 2 August 2012 at ExCeL London. The tournament was a single elimination tournament with a third place playoff played between the two losing
semi-finalists. In the 2008 event all three medals were won by Chinese athletes with Ma Lin taking gold.
</item 5>

<item 6>
Cricket World Cup
Sri Lanka as a co-host of the 1996 Cricket World Cup was the first host to win the tournament though the final was held in Pakistan. India won in 2011 as host
and was the first team to win in a final played in their own country. Australia repeated the feat in 2015. England is the only other host to have made the
final, in 1979. Other countries which have achieved or equalled their best World Cup results while co-hosting the tournament are New Zealand as finalists in
2015; Zimbabwe who reached the Super Six in 2003; and Kenya as semi-finalists in 2003. In 1987, co-hosts India and Pakistan both reached the semi-finals, but
were eliminated by Australia and England respectively. Australia in 1992, England in 1999, South Africa in 2003, and Bangladesh in 2011 have been the host teams
that were eliminated in the first round.
</item 6>

<item 7>
Kazakhstan at the Olympics
Kazakhstan first participated at the Olympic Games as an independent nation in 1994, and has sent athletes to compete in every Games since then. Prior to the
dissolution of the Soviet Union, Kazakh athletes competed as part of the Soviet Union at the Olympics, and were also part of the Unified Team in 1992.
</item 7>

<item 8>
1958 Asian Games
A record total of 1,820 athletes representing 20 member nations of the Asian Games Federation participated in the Games. The number of participating countries
was also greatest in comparison to the first two editions of the Games.
</item 8>

<item 9>
Ohio
On February 19, 1803, U.S. President Thomas Jefferson signed an act of Congress that approved Ohio's boundaries and constitution. However, Congress had never
passed a resolution formally admitting Ohio as the 17th state. The current custom of Congress declaring an official date of statehood did not begin until 1812,
with Louisiana's admission as the 18th state. Although no formal resolution of admission was required, when the oversight was discovered in 1953, Ohio
congressman George H. Bender introduced a bill in Congress to admit Ohio to the Union retroactive to March 1, 1803, the date on which the Ohio General Assembly
first convened. At a special session at the old state capital in Chillicothe, the Ohio state legislature approved a new petition for statehood that was
delivered to Washington, D.C. on horseback. On August 7, 1953 (the year of Ohio's 150th anniversary), President Eisenhower signed a congressional joint
resolution that officially declared March 1, 1803, the date of Ohio's admittance into the Union.
</item 9>

<item 10>
Li Jiaman
Li Jiaman (born 18 August 1997) is a Chinese archer, who participated in the 2014 Summer Youth Olympics. She was the sole representative of the host-country
China in the archery competition.
</item 10>

<item 11>
Cindy Brown (basketball)
Cynthia Louise "Cindy" Brown (born March 16, 1965) is a retired American women's basketball player, at the college, Olympic and professional levels. Brown was a
member of the USA Basketball team which went on to win a gold medal at the Pan American Games in Indianapolis, Indiana in 1987, and the gold medal at the 1988
Olympics in Seoul. She was also a member of the gold medal winning team for the USA at the 1985 World University Games, and the 1986 World Championship team.
</item 11>

<item 12>
Purna Swaraj
The Congress regularly observed 26 January as the Independence Day of India -- commemorating those who campaigned for Indian independence. In 1947, the British
agreed to transfer power and political finesse to India, and 15 August became the official Independence Day. However, the new Constitution of India, as drafted
and approved by the Constituent Assembly, was mandated to take effect on 26 January 1950, to commemorate the 1930 declaration. On that day in 1950, India became
a republic. 26 January is now celebrated as Republic Day of India every year.
</item 12>

<item 13>
Greece
During the 19th and 20th centuries there was a major dispute known as the Greek language question, on whether the official language of Greece should be the
archaic Katharevousa, created in the 19th century and used as the state and scholarly language, or the Dimotiki, the form of the Greek language which evolved
naturally from Byzantine Greek and was the language of the people. The dispute was finally resolved in 1976, when Dimotiki was made the only official variation
of the Greek language, and Katharevousa fell to disuse.
</item 13>

<item 14>
Ice hockey at the 2018 Winter Olympics – Women's tournament
2018 Winter Olympics Tournament details Host country South Korea Dates 10 -- 22 February Teams 8 Venue (s) 2 (in 1 host city) Final positions Champions United
States (2nd title) Runner - up Canada Third place Finland Fourth place Olympic Athletes from Russia Tournament statistics Matches played 22 Goals scored 109
(4.95 per match) Attendance 85,565 (3,889 per match) Scoring leader (s) Alina Müller (10 points) MVP Mélodie Daoust ← 2014 2022 →
</item 14>

<item 15>
Sport
Artifacts and structures suggest sport in China as early as 2000 BC. Gymnastics appears to have been popular in China's ancient past. Monuments to the Pharaohs
indicate that a number of sports, including swimming and fishing, were well-developed and regulated several thousands of years ago in ancient Egypt. Other
Egyptian sports included javelin throwing, high jump, and wrestling. Ancient Persian sports such as the traditional Iranian martial art of Zourkhaneh had a
close connection to warfare skills. Among other sports that originated in ancient Persia are polo and jousting.
</item 15>

<item 16>
Great power
When World War II started in 1939, it divided the world into two alliances—the Allies (the United Kingdom and France at first in Europe, China in Asia since
1937, followed in 1941 by the Soviet Union, the United States); and the Axis powers consisting of Germany, Italy and Japan.[nb 1] During World War II, the
United States, United Kingdom, and Soviet Union controlled Allied policy and emerged as the "Big Three". The Republic of China and the Big Three were referred
as a "trusteeship of the powerful"  and were recognized as the Allied "Big Four" in Declaration by United Nations in 1942. These four countries were referred as
the "Four Policemen" of the Allies and considered as the primary victors of World War II. The importance of France was acknowledged by their inclusion, along
with the other four, in the group of countries allotted permanent seats in the United Nations Security Council.
</item 16>

<item 17>
The Times
On 26 July 2012, to coincide with the official start of the London 2012 Olympics and the issuing of a series of souvenir front covers, The Times added the
suffix "of London" to its masthead.
</item 17>

<item 18>
1926 Men's European Water Polo Championship
The 1926 Men's European Water Polo Championship was the 1st edition of the event, organised by the Europe's governing body in aquatics, the Ligue Européenne de
Natation. The event took place between 18–22 August in Budapest, Hungary as an integrated part of the 1926 European Aquatics Championships.
</item 18>

<item 19>
2008 Summer Olympics torch relay
Xinhua and CCTV quoted relay spectators who condemned the protests, to a greater extent than most Western media, but did not quote any alternate viewpoints,
providing no coverage of support for the protests by some ordinary citizens in Western countries. It quoted athletes who expressed pride at taking part in the
relays, to a greater extent than Western media, but not those who, like Marie-José Pérec, expressed understanding and support for the protestors. The Beijing
Organising Committee for the Games mentioned the "smiling faces of the elderly, children and the artists on the streets", of cheering and supportive Londoners.
Xinhua said that protesters were "radicals" who "trampled human rights" and whose activities were condemned by "the people of the world who cordially love the
Olympic spirit".
</item 19>

<item 20>
Figure skating
The ISU was founded in 1892. The first European Championships were held in 1891, and the first World Championships were held in 1896 and won by Gilbert Fuchs.
Only men competed in these events. In 1902, a woman, Madge Syers, entered the World competition for the first time, finishing second. The ISU quickly banned
women from competing against men, but established a separate competition for ``ladies ''in 1906. Pair skating was introduced at the 1908 World Championships,
where the title was won by Anna Hübler / Heinrich Burger. Figure skating's Olympic debut came at the 1908 Summer Olympics -- it was the first winter sport
introduced to the Olympics.
</item 20>

<item 21>
Frank Synott
Francis Allen "Red" Synott (December 28, 1890 in Chatham, New Brunswick – October 12, 1945 in Boston, Massachusetts) was an ice hockey star of the early 1920s,
playing on the first two United States hockey teams, and winning silver medals with them in 1920 and 1924. Besides the Olympics, he won a world championship
with the U.S. in 1920.
</item 21>

<item 22>
2001 World Men's Handball Championship
The 2001 World Men's Handball Championship took place in France from 23 January to 4 February 2001. It was the 17th edition of the World Championship in team
handball and the hosts won the championship.
</item 22>

<item 23>
Great power
The victorious great powers also gained an acknowledgement of their status through permanent seats at the League of Nations Council, where they acted as a type
of executive body directing the Assembly of the League. However, the Council began with only four permanent members—the United Kingdom, France, Italy, and
Japan—because the United States, meant to be the fifth permanent member, left because the US Senate voted on 19 March 1920 against the ratification of the
Treaty of Versailles, thus preventing American participation in the League.
</item 23>

<item 24>
1952 Winter Olympics
Thirty nations sent competitors, which was the highest number of participants at a Winter Games. New Zealand and Portugal took part in the Winter Olympic Games
for the first time. Australia, Germany, and Japan returned after a 16-year absence. South Korea, Liechtenstein, and Turkey competed in 1948 but did not
participate in the 1952 Games.
</item 24>

<item 25>
Indian National Army
Under Bose's leadership, the INA drew ex-prisoners and thousands of civilian volunteers from the Indian expatriate population in Malaya (present - day Malaysia)
and Burma. This second INA fought along with the Imperial Japanese Army against the British and Commonwealth forces in the campaigns in Burma, in Imphal and at
Kohima, and later against the successful Burma Campaign of the Allies.
</item 25>

<item 26>
1980 Summer Olympics boycott
The 1980 Summer Olympics boycott was one part of a number of actions initiated by the United States to protest the Soviet invasion of Afghanistan. The Soviet
Union, which hosted the 1980 Summer Olympics, and other countries would later boycott the 1984 Summer Olympics in Los Angeles.
</item 26>

<item 27>
Socialist Party of Oregon (Columbia County, Oregon)
The Socialist Party of Oregon in Columbia County, Oregon began around the First Red Scare. The first year (1914) it went mainstream, the Socialist party had 27
more registered members than the Prohibition Party, who were some members of the Suffrage movement. The Socialist party was similar to the Progressive Party in
the county, as it tried from the outskirts of government to make change. While Socialism failed its first year, it still received attention from the press who
was aware of the October Revolution (1918) in Russia (Now the Soviet Union) by a similarly named government led by Vladimir Lenin.
</item 27>

<item 28>
British Togoland
Following the Second World War, the political status of British Togoland changed – it became a United Nations Trust Territory, although still administered by
the United Kingdom. During the decolonization of Africa, a plebiscite was organised in British Togoland in May 1956 to decide the future of the territory. A
majority of voters taking part voted to merge the territory with the neighbouring Gold Coast, a British Crown colony.
</item 28>

<item 29>
Official Languages Act (Canada)
In 1969, the law was adopted with all - party support in the House of Commons. Despite this, there was not universal support for the law. The premiers of the
three Prairie provinces requested, early in 1969, that the Official Languages Bill be referred to the Supreme Court of Canada to determine its
constitutionality. They maintained, along with JT Thorson, the former president of the Exchequer Court of Canada, that the bill was outside the powers of the
Parliament of Canada. The reference to the court was never made, but the legal question was resolved in 1974, when the Supreme Court ruled, in Jones v. Attorney
General of New Brunswick, that the subject matter of the bill was within federal jurisdiction.
</item 29>

<item 30>
Yugoslavia at the Olympics
Federal Republic of Yugoslavia, formed as a joint state by only Montenegro and Serbia after the breakup of Yugoslavia, from 1992–2002 (due to UN ban allowed to
compete as Independent Olympic Participants at the 1992 Summer Olympics and was not allowed to compete at 1994 Winter Olympics)Two of the successor nations
(Croatia and Slovenia) began to compete as independent teams at the Olympics starting at the 1992 Winter Games and Bosnia and Herzegovina at the 1992 Summer
Games and as of the 2008 Summer Olympics, all six successor nations, former socialist republics, have participated independently. Kosovo, a former autonomous
province, made its Olympic debut as an independent national team at the 2016 Summer Olympics.
</item 30>

<item 31>
Baseball at the 1984 Summer Olympics
Baseball at the 1984 Summer Olympics was a demonstration sport. Although single exhibition games had been played in conjunction with five previous Olympics, it
was the first time that the sport was officially included in the program, and also the first time that the sport was played in Olympics held in the United
States. Eight teams competed in Los Angeles, California in the tournament. Games were held at Dodger Stadium. Cuba, after winning the gold medal at the 1983 Pan
American Games, was to participate, but did not as a result of the Soviet-led boycott.
</item 31>

<item 32>
2004 Summer Olympics
The Games saw 10,625 athletes compete, some 600 more than expected, accompanied by 5,501 team officials from 201 countries. There were 301 medal events in 28
different sports. Athens 2004 marked the first time since the 1996 Summer Olympics that all countries with a National Olympic Committee were in attendance. 2004
also marked the return of the Olympic Games to the city where they began. Having previously hosted the Olympics in 1896, Athens became one of only four cities
to have hosted the Summer Olympic Games on two separate occasions at the time (together with Paris, London and Los Angeles
</item 32>

<item 33>
Scotland national rugby union team
``Flower of Scotland ''has been used since 1990 as Scotland's unofficial national anthem. It was written by Roy Williamson of The Corries in 1967, and adopted
by the SRU to replace`` God Save the Queen''. In the first year of using ``Flower of Scotland ''as an anthem, Scotland walked onto the pitch at the beginning of
the Five Nations Championship deciding match against England. This combination was explosive and Scotland went on to beat England 13 -- 7 and win the Five
Nations Championship with a Grand Slam.
</item 33>

<item 34>
World Open (snooker)
Following Barry Hearn's takeover of the World Professional Billiards and Snooker Association, the Grand Prix was reformatted and renamed to World Open. The
event gave a chance for amateurs to play alongside professionals. The amateurs had to win 3 matches to qualify for the main draw. On 9 January 2012 it was
announced, that the World Open would be held in the next five years in Haikou on the Hainan Island. In November 2014, it was announced that the tournament would
not be held in the 2014 / 2015 season after the contract with the promoter was not renewed and a new venue was not found in time. The event returned in the 2016
/ 2017 season.
</item 34>

<item 35>
1998 FIFA World Cup
The tournament was won by host country France, who beat defending champions Brazil 3 -- 0 in the final. France won their first title, becoming the seventh
nation to win a World Cup, and the sixth (after Uruguay, Italy, England, West Germany and Argentina) to win the tournament on home soil. Croatia, Jamaica, Japan
and South Africa made their first appearances in the finals.
</item 35>

<item 36>
Joseph Crockett
Joseph "Joe" William Crockett (February 16, 1905 – July 11, 2001) was an American sport shooter who competed in the 1924 Summer Olympics.
</item 36>

<item 37>
Yale University
Between 1892, when Harvard and Yale met in one of the first intercollegiate debates, and 1909, the year of the first Triangular Debate of Harvard, Yale, and
Princeton, the rhetoric, symbolism, and metaphors used in athletics were used to frame these early debates. Debates were covered on front pages of college
newspapers and emphasized in yearbooks, and team members even received the equivalent of athletic letters for their jackets. There even were rallies sending off
the debating teams to matches. Yet, the debates never attained the broad appeal that athletics enjoyed. One reason may be that debates do not have a clear
winner, as is the case in sports, and that scoring is subjective. In addition, with late 19th-century concerns about the impact of modern life on the human
body, athletics offered hope that neither the individual nor the society was coming apart.
</item 37>

<item 38>
President of the International Olympic Committee
President of the International Olympic Committee Président du Comité international olympique Olympic rings Incumbent Thomas Bach since 10 September 2013
International Olympic Committee Style His Excellency Member of IOC Executive Board Residence Lausanne Palace Seat IOC Headquarters, Lausanne, Switzerland
Appointer IOC Session Elected by the IOC Members by secret ballot Term length Eight years Renewable once for four years Constituting instrument Olympic Charter
Formation 1894 First holder Demetrius Vikelas Website International Olympic Committee
</item 38>

<item 39>
Albania at the Olympics
Albania first participated at the Summer Olympic Games in 1972. They missed the next four games, two of them due to the 1980 and 1984 boycotts, but returned for
the 1992 games in Barcelona. They have appeared in all games since then. They made their Winter Olympic Games debut in 2006. Albania normally competes in events
that include swimming, athletics, weightlifting, shooting and wrestling. The country has not yet won an Olympic medal, and along with Bosnia and Herzegovina, it
is the only European non-microstate without an Olympic medal. They have been represented by the Albanian National Olympic Committee since 1972.
</item 39>

<item 40>
Table tennis at the 2012 Summer Paralympics
Table tennis at the 2012 Summer Paralympics in London took place from Thursday 30 August to Saturday 8 September 2012 at ExCeL Exhibition Centre. 276 athletes,
174 men and 102 women, competed in 29 events. Table tennis events have been held at the Paralympics since the first Games in Rome in 1960.
</item 40>

<item 41>
Olga Kuragina
She competed for the USSR in the 1980 Summer Olympics held in Moscow, in the Pentathlon where she won the bronze medal behind team mates Nadezhda Tkachenko and
Olga Rukavishnikova for a Soviet clean sweep in the last Olympic pentathlon competition, after 1980 the women competed in the heptathlon event instead.
</item 41>

<item 42>
Wales at the FIFA World Cup
The FIFA World Cup is an international association football competition contested by the men's national teams of the members of Fédération Internationale de
Football Association (FIFA), the sport's global governing body. The championship has been contested every four years since the first tournament in 1930, except
in 1942 and 1946, due to World War II. The Wales national football team has entered every World Cup since the 1950 tournament, but to date has only qualified
for one World Cup, in 1958. On that occasion, they reached the quarter - finals before being eliminated by eventual winners Brazil.
</item 42>

<item 43>
British Raj
The British Raj (/ rɑːdʒ /; from rāj, literally, ``rule ''in Hindustani) was the rule by the British Crown in the Indian subcontinent between 1858 and 1947. The
rule is also called Crown rule in India, or direct rule in India. The region under British control was commonly called British India or simply India in
contemporaneous usage, and included areas directly administered by the United Kingdom, which were collectively called British India, and those ruled by
indigenous rulers, but under British tutelage or paramountcy, and called the princely states. The de facto political amalgamation was also called the Indian
Empire and after 1876 issued passports under that name. As India, it was a founding member of the League of Nations, a participating nation in the Summer
Olympics in 1900, 1920, 1928, 1932, and 1936, and a founding member of the United Nations in San Francisco in 1945.
</item 43>

<item 44>
Kingdom of Iceland
On 1 December 1918, the Act of Union, an agreement with Denmark, recognized Iceland as a fully sovereign state, an independent country in personal union with
Denmark through a common monarch. The Kingdom of Iceland established its own flag and coat of arms and asked that Denmark represent its foreign affairs and
defence interests on its behalf while retaining full control over its foreign affairs and defence. Iceland opened its first Embassy in 1920. The Act would be
reviewed in 1940 and could be revoked three years later if agreement to continue it could not be reached.
</item 44>

<item 45>
United States men's national soccer team
The United States men's national soccer team is controlled by the United States Soccer Federation and competes in the Confederation of North, Central American
and Caribbean Association Football. The team has appeared in ten FIFA World Cups, including the first in 1930, where they reached the semi-finals. The U.S.
participated in the 1934 and 1950 World Cups, winning 1 -- 0 against England in the latter. After 1950, the U.S. did not qualify for the World Cup until 1990.
The U.S. hosted the 1994 World Cup, where they lost to Brazil in the round of sixteen. They qualified for five more consecutive World Cups after 1990 (for a
total of seven straight appearances, a feat shared with only seven other nations), becoming one of the tournament's regular competitors and often advancing to
the knockout stage. The U.S. reached the quarter - finals of the 2002 World Cup, where they lost to Germany.
</item 45>

<item 46>
United States Olympic Training Center
The Colorado Springs OTC was the first to be built, and has been the home of the U.S. Olympic Committee since 1978. Its location on the former Ent Air Force
Base was selected for its relatively high elevation, which is often thought to improve training effectiveness. Its facilities include an Olympic - size swimming
pool, an indoor shooting range, the Olympic Training Center Velodrome, two sports centers housing numerous gymnasiums and weight rooms, and a sports science
laboratory, in addition to an athlete center and dining hall, several dormitories, a visitors' center, and the offices of both the USOC and U.S. Paralympics.
</item 46>

<item 47>
The Championships, Wimbledon
In 1884, the club added Ladies' Singles and Gentlemen's Doubles competitions. Ladies' Doubles and Mixed Doubles events were added in 1913. Until 1922, the
reigning champion had to play only in the final, against whomever had won through to challenge him/her. As with the other three Major or Grand Slam events,
Wimbledon was contested by top-ranked amateur players; professional players were prohibited from participating. This changed with the advent of the open era in
1968. No British man won the singles event at Wimbledon between Fred Perry in 1936 and Andy Murray in 2013, while no British woman has won since Virginia Wade
in 1977, although Annabel Croft and Laura Robson won the Girls' Championship in 1984 and 2008 respectively. The Championship was first televised in 1937.
</item 47>

<item 48>
British Raj
This system of governance was instituted on 28 June 1858, when, after the Indian Rebellion of 1857, the rule of the British East India Company was transferred
to the Crown in the person of Queen Victoria (who, in 1876, was proclaimed Empress of India). It lasted until 1947, when Britain ′ s Indian Empire was
partitioned into two sovereign dominion states: the Dominion of India (later the Republic of India) and the Dominion of Pakistan (later the Islamic Republic of
Pakistan, the eastern part of which, still later, became the People's Republic of Bangladesh). At the inception of the Raj in 1858, Lower Burma was already a
part of British India; Upper Burma was added in 1886, and the resulting union, Burma, was administered as an autonomous province until 1937, when it became a
separate British colony, gaining its own independence in 1948.
</item 48>

<item 49>
1983 America's Cup
The 1983 America's Cup was the occasion of the first winning challenge to the New York Yacht Club, which had successfully defended the cup over a period of 132
years. An Australian syndicate representing the Royal Perth Yacht Club fielded the Australia II, skippered by John Bertrand, against defender Liberty, skippered
by Dennis Conner. Australia II won the match races to win the America's Cup, ending the longest winning streak in sporting history and ending U.S. domination of
the racing series.
</item 49>

<item 50>
Cricket World Cup
The first World Cup was organised in England in June 1975, with the first ODI cricket match having been played only four years earlier. However, a separate
Women's Cricket World Cup had been held two years before the first men's tournament, and a tournament involving multiple international teams had been held as
early as 1912, when a triangular tournament of Test matches was played between Australia, England and South Africa. The first three World Cups were held in
England. From the 1987 tournament onwards, hosting has been shared between countries under an unofficial rotation system, with fourteen ICC members having
hosted at least one match in the tournament.
</item 50>

<item 51>
East Germany–West Germany football rivalry
On national team level West Germany played its first post-war international on 22 November 1950 against Switzerland in Stuttgart, while East Germany played
their first game against Poland on 21 September 1952 in Warsaw and its 293rd and last on 12 September 1990 against Belgium in Brussels. The two sides met just
once on senior national team level, on 22 June 1974, in a group game of the 1974 FIFA World Cup, held in West Germany. The game in Hamburg, in front of 62,000,
was won 1 -- 0 by the guest team courtesy to a goal by Jürgen Sparwasser. East Germany finished the tournament in sixth place while West Germany won the FIFA
World Cup. For the East it was the only participation while the West won the 1954 and 1990 editions as well. The two countries never met again at this level
despite West Germany frequently requesting a rematch but the East declining, despite strong interest from East German players, coaches and fans.
</item 51>

<item 52>
Official Languages Act (Canada)
The Official Languages Act (French: Loi sur les langues officielles) is a Canadian law that came into force on September 9, 1969, which gives French and English
equal status in the government of Canada. This makes them ``official ''languages, having preferred status in law over all other languages. Although the Official
Languages Act is not the only piece of federal language law, it is the legislative keystone of Canada's official bilingualism. It was substantially amended in
1988. Both languages are equal in Canada's government and in all the services it controls, such as the courts.
</item 52>

<item 53>
Indian National Army
The Indian National Army (INA; Azad Hind Fauj / ˈɑːzɑːð ˈhinð ˈfɔːdʒ /; lit.: Free Indian Army) was an armed force formed by Indian nationalists in 1942 in
Southeast Asia during World War II. Its aim was to secure Indian independence from British rule. It formed an alliance with Imperial Japan in the latter's
campaign in the Southeast Asian theatre of WWII. The army was first formed in 1942 under Mohan Singh, by Indian PoWs of the British - Indian Army captured by
Japan in the Malayan campaign and at Singapore. This first INA collapsed and was disbanded in December that year after differences between the INA leadership
and the Japanese military over its role in Japan's war in Asia. It was revived under the leadership of Subhas Chandra Bose after his arrival in Southeast Asia
in 1943. The army was declared to be the army of Bose's Arzi Hukumat - e-Azad Hind (the Provisional Government of Free India).
</item 53>

<item 54>
Gandhi–Irwin Pact
The Gandhi Irwin Pact was a political agreement signed by Mahatma Gandhi and the then Viceroy of India, Lord Irwin on 5 March 1931 before the second Round Table
Conference in London. Before this, the viceroy Lord Irwin announced in October 1929, a vague offer of 'dominion status' for India in an unspecified future and a
Round Table Conference to discuss a future constitution. The second round table conference which was held in 1931.
</item 54>

<item 55>
The King's Speech
The King's Speech is a 2010 British historical drama film directed by Tom Hooper and written by David Seidler. Colin Firth plays the future King George VI who,
to cope with a stammer, sees Lionel Logue, an Australian speech and language therapist played by Geoffrey Rush. The men become friends as they work together,
and after his brother abdicates the throne, the new king relies on Logue to help him make his first wartime radio broadcast on Britain's declaration of war on
Germany in 1939.
</item 55>

<item 56>
A League of Their Own
In 1988, Dottie Hinson (Geena Davis) attends the opening of the new All - American Girls Professional Baseball League (AAGPBL) exhibit at the Baseball Hall of
Fame. She sees many of her former teammates and friends, prompting a flashback to 1943.
</item 56>

<item 57>
Group Portrait with a Lady
Group Portrait with a Lady () is a 1977 German-French drama film directed by Aleksandar Petrović. It was entered into the 1977 Cannes Film Festival. It is based
on the novel of the same name.
</item 57>

<item 58>
Josip Broz Tito
On 7 April 1963, the country changed its official name to the Socialist Federal Republic of Yugoslavia. Reforms encouraged private enterprise and greatly
relaxed restrictions on freedom of speech and religious expression. Tito subsequently went on a tour of the Americas. In Chile, two government ministers
resigned over his visit to that country. In the autumn of 1960 Tito met President Dwight D. Eisenhower at the United Nations General Assembly meeting. Tito and
Eisenhower discussed a range of issues from arms control to economic development. When Eisenhower remarked that Yugoslavia's neutralism was "neutral on his
side", Tito replied that neutralism did not imply passivity but meant "not taking sides".
</item 58>

<item 59>
Dissolution of the Soviet Union
On December 7, 1989, the Communist Party of Lithuania under the leadership of Algirdas Brazauskas, split from the Communist Party of the Soviet Union and
abandoned its claim to have a constitutional ``leading role ''in politics. A smaller loyalist faction of the Communist Party, headed by hardliner Mykolas
Burokevičius, was established and remained affiliated with the CPSU. However, Lithuania's governing Communist Party was formally independent from Moscow's
control -- a first for Soviet Republics and a political earthquake that prompted Gorbachev to arrange a visit to Lithuania the following month in a futile
attempt to bring the local party back under control. The following year, the Communist Party lost power altogether in multiparty parliamentary elections which
had caused Vytautas Landsbergis to become the first non-Communist president of Lithuania since its forced incorporation into the USSR.
</item 59>

<item 60>
Samoa
After repeated efforts by the Samoan independence movement, the New Zealand Western Samoa Act 1961 of 24 November 1961 granted Samoa independence effective 1
January 1962, upon which the Trusteeship Agreement terminated. Samoa also signed a friendship treaty with New Zealand. Samoa, the first small-island country in
the Pacific to become independent, joined the Commonwealth of Nations on 28 August 1970. While independence was achieved at the beginning of January, Samoa
annually celebrates 1 June as its independence day.
</item 60>

<item 61>
Labour Party (UK)
The Communist Party of Great Britain was refused affiliation to the Labour Party between 1921 and 1923. Meanwhile, the Liberal Party declined rapidly, and the
party also suffered a catastrophic split which allowed the Labour Party to gain much of the Liberals' support. With the Liberals thus in disarray, Labour won
142 seats in 1922, making it the second largest political group in the House of Commons and the official opposition to the Conservative government. After the
election the now-rehabilitated Ramsay MacDonald was voted the first official leader of the Labour Party.
</item 61>

<item 62>
United States men's national basketball team
1982) Bronze: (1974, 1990, 1998, 2006) FIBA AmeriCup Appearances 9 Medals Gold: (1992, 1993, 1997, 1999, 2003, 2007, 2017) Silver: (1989) Uniforms Home
Alternate Away First international United States 2 -- 0 Spain (forfeit) Berlin, Germany -- August 7, 1936 Biggest win United States 156 -- 73 Nigeria London,
United Kingdom -- August 2, 2012 Biggest defeat United States 37 -- 62 Soviet Union Santiago, Chile -- January 28, 1959
</item 62>

<item 63>
British Empire
The pro-decolonisation Labour government, elected at the 1945 general election and led by Clement Attlee, moved quickly to tackle the most pressing issue facing
the empire: that of Indian independence. India's two major political parties—the Indian National Congress and the Muslim League—had been campaigning for
independence for decades, but disagreed as to how it should be implemented. Congress favoured a unified secular Indian state, whereas the League, fearing
domination by the Hindu majority, desired a separate Islamic state for Muslim-majority regions. Increasing civil unrest and the mutiny of the Royal Indian Navy
during 1946 led Attlee to promise independence no later than 1948. When the urgency of the situation and risk of civil war became apparent, the newly appointed
(and last) Viceroy, Lord Mountbatten, hastily brought forward the date to 15 August 1947. The borders drawn by the British to broadly partition India into Hindu
and Muslim areas left tens of millions as minorities in the newly independent states of India and Pakistan. Millions of Muslims subsequently crossed from India
to Pakistan and Hindus vice versa, and violence between the two communities cost hundreds of thousands of lives.
</item 63>

<item 64>
Union Jack
The origins of the earlier flag of Great Britain date back to 1606. James VI of Scotland had inherited the English and Irish thrones in 1603 as James I, thereby
uniting the crowns of England, Scotland, and Ireland in a personal union, although the three kingdoms remained separate states. On 12 April 1606, a new flag to
represent this regal union between England and Scotland was specified in a royal decree, according to which the flag of England (a red cross on a white
background, known as St George's Cross), and the flag of Scotland (a white saltire on a blue background, known as the Saltire or St Andrew's Cross), would be
joined together, forming the flag of England and Scotland for maritime purposes. King James also began to refer to a ``Kingdom of Great Britaine '', although
the union remained a personal one.
</item 64>

<item 65>
Guyana
Guyana is the only South American nation in which English is the official language. The majority of the population, however, speak Guyanese Creole, an English -
based creole language, as a first language. Guyana is part of the Anglophone Caribbean. CARICOM, of which Guyana is a member, is headquartered in Guyana's
capital and largest city, Georgetown. In 2008, the country joined the Union of South American Nations as a founding member.
</item 65>

<item 66>
Potsdam Conference
The Potsdam Conference (German: Potsdamer Konferenz) was held at Cecilienhof, the home of Crown Prince Wilhelm, in Potsdam, occupied Germany, from 17 July to 2
August 1945. (In some older documents it is also referred to as the Berlin Conference of the Three Heads of Government of the USSR, USA and UK.) Participants
were the Soviet Union, the United Kingdom, and the United States. The three powers were represented by Communist Party General Secretary Joseph Stalin, Prime
Ministers Winston Churchill and, later, Clement Attlee, and President Harry S. Truman.
</item 66>

<item 67>
Sailing at the 1920 Summer Olympics – 12 Metre
The 12-metre class was a sailing event on the Sailing at the 1920 Summer Olympics program in Ostend. Two type of 12 Metre classes were used. Four races were
scheduled in each type. In total 18 sailors, on 2 boats, from 1 nation entered in the 12 Metre.
</item 67>

<item 68>
Portugal
This in turn led to the establishment of the right-wing dictatorship of the Estado Novo under António de Oliveira Salazar in 1933. Portugal was one of only five
European countries to remain neutral in World War II. From the 1940s to the 1960s, Portugal was a founding member of NATO, OECD and the European Free Trade
Association (EFTA). Gradually, new economic development projects and relocation of mainland Portuguese citizens into the overseas provinces in Africa were
initiated, with Angola and Mozambique, as the largest and richest overseas territories, being the main targets of those initiatives. These actions were used to
affirm Portugal's status as a transcontinental nation and not as a colonial empire.
</item 68>

<item 69>
Warsaw Pact
In July 1963 the Mongolian People's Republic asked to join the Warsaw Pact under Article 9 of the treaty. For this purpose a special protocol should have been
taken since the text of the treaty applied only to Europe. Due to the emerging Sino-Soviet split, Mongolia remained on observer status. Soviet stationing troops
were agreed to stay in Mongolia from 1966.
</item 69>

<item 70>
FIFA World Cup
FIFA World Cup Founded 1930; 88 years ago (1930) Region International (FIFA) Number of teams 32 (finals) 211 (eligible to enter qualification) Related
competitions FIFA Confederations Cup Current champions France (2nd title) Most successful team (s) Brazil (5 titles) Television broadcasters List of
broadcasters Website fifa.com/worldcup/
</item 70>

<item 71>
1923 International Cross Country Championships
The 1923 International Cross Country Championships was held in Maisons-Laffitte, France, at the Hippodrome de Maisons-Laffitte on March 25, 1923. Athletes from
Belgium were participating for the first time. A report on the event was given in the Glasgow Herald.
</item 71>

<item 72>
Zimbabwe at the Olympics
Zimbabwe participated for the first time at the Olympic Games under its current name in 1980, and has sent athletes to compete in every Summer Olympic Games
since then. Previously, it competed at the Games under the name Rhodesia in 1928, 1960 and 1964. The 2014 Winter Olympics in Sochi marked Zimbabwe's first
participation at the Winter Olympic Games, with Oskar Hauser, the Austrian born Zimbabwean, participating in the biathlon.
</item 72>

<item 73>
Estonia
Sport plays an important role in Estonian culture. After declaring independence from Russia in 1918, Estonia first competed as a nation at the 1920 Summer
Olympics, although the National Olympic Committee was established in 1923. Estonian athletes took part of the Olympic Games until the country was annexed by the
Soviet Union in 1940. The 1980 Summer Olympics Sailing regatta was held in the capital city Tallinn. After regaining independence in 1991, Estonia has
participated in all Olympics. Estonia has won most of its medals in athletics, weightlifting, wrestling and cross-country skiing. Estonia has had very good
success at the Olympic games given the country's small population. Estonia's best results were being ranked 13th in the medal table at the 1936 Summer Olympics,
and 12th at the 2006 Winter Olympics.
</item 73>

<item 74>
Olympic Games ceremony
Each country's delegation is led by a sign with the name of their country and by their nation's flag. Traditionally, Greece always enters first and leads the
parade because of its historical status as the progenitor of the Olympics, and the host nation enters last. All other participating teams enter after Greece and
before the host nation, in order according to a language selected by the organizing committee for those games, which is usually the dominant language in the
area of the host city. Announcers announce each country's name in English, French and the dominant language of the area of the host city, if neither English nor
French is the dominant language.
</item 74>

<item 75>
Madagascar
The High Constitutional Court observed in its decision that, in the absence of a language law, French still had the character of an official language.In the
Constitution of 2007, Malagasy remained the national language while official languages were reintroduced: Malagasy, French, and English. English was removed as
an official language from the constitution approved by voters in the November 2010 referendum. The outcome of the referendum, and its consequences for official
and national language policy, are not recognized by the political opposition, who cite lack of transparency and inclusiveness in the way the election was
organized by the High Transitional Authority.
</item 75>

<item 76>
Name of Canada
Until the 1950s, the term Dominion of Canada was commonly used to identify the country. As Canada acquired political authority and autonomy from the United
Kingdom, the federal government began using simply Canada on state documents. The transition away from the use of Dominion was formally reflected in 1982 with
the passage of the Canada Act, which refers only to Canada. Later that year, the national holiday was renamed from Dominion Day to Canada Day. Section 4 of the
1867 BNA Act also declares that:
</item 76>

<item 77>
British Empire
Burma, which had been administered as part of the British Raj, and Sri Lanka gained their independence the following year in 1948. India, Pakistan and Sri Lanka
became members of the Commonwealth, while Burma chose not to join.
</item 77>

<item 78>
List of IIHF World Championship medalists
As of 2016, 81 tournaments have been staged. From 1920 to 1930, the Winter Olympic Games Ice Hockey Tournaments held counted as the World Championships and no
tournaments in between were held. No championships were held from 1940 to 1946 due to World War II, nor during the Olympic years 1980, 1984 and 1988. Ten
nations have won a gold medal at the World Championships and a total of fourteen have won medals. Canada has won 48 medals, the most of any nation. The Soviet
Union, which began competing in 1954 and last competed in 1991, captured a medal in every tournament they entered. In winning the 2006 World Championships,
Sweden became the first nation in sports history to win an Olympic gold as well as a separate World Championship in the same season.
</item 78>

<item 79>
2014 Commonwealth Games opening ceremony
The final part of the Queen's Baton Relay was run by 32 Scottish volunteers nominated for giving their time to developing the nation's youth through sport. The
baton was then passed to Sir Chris Hoy, who delivered it to President of the Commonwealth Games Federation HRH Prince Imran and the Queen. The display of the
message concealed within the baton was delayed by a difficulty in opening the device.
</item 79>

<item 80>
Estonia
In 1989, during the "Singing Revolution", in a landmark demonstration for more independence, more than two million people formed a human chain stretching
through Lithuania, Latvia and Estonia, called the Baltic Way. All three nations had similar experiences of occupation and similar aspirations for regaining
independence. The Estonian Sovereignty Declaration was issued on 16 November 1988. On 20 August 1991, Estonia declared formal independence during the Soviet
military coup attempt in Moscow, reconstituting the pre-1940 state. The Soviet Union recognised the independence of Estonia on 6 September 1991. The first
country to diplomatically recognise Estonia's reclaimed independence was Iceland. The last units of the Russian army left on 31 August 1994.
</item 80>

<item 81>
The Championships, Wimbledon
In 1884, the club added Ladies' Singles and Gentlemen's Doubles competitions. Ladies' Doubles and Mixed Doubles events were added in 1913. Until 1922, the
reigning champion had to play only in the final, against whomever had won through to challenge him / her. As with the other three Major or Grand Slam events,
Wimbledon was contested by top - ranked amateur players, professional players were prohibited from participating. This changed with the advent of the open era
in 1968. No British man won the singles event at Wimbledon between Fred Perry in 1936 and Andy Murray in 2013, while no British woman has won since Virginia
Wade in 1977, although Annabel Croft and Laura Robson won the Girls' Championship in 1984 and 2008 respectively. The Championship was first televised in 1937.
</item 81>

<item 82>
84th Academy Awards
The winners were announced during the awards ceremony on February 26, 2012. The Artist was the second silent feature to win Best Picture. The 1927 film Wings
was the first such film to achieve this distinction at the inaugural awards ceremony in 1929. Moreover, it was also the first black - and - white feature to win
Best Picture since 1993's Schindler's List. Best Actor winner Jean Dujardin became the first French actor to win an Oscar. With her latest win for Best Actress,
Meryl Streep became the fifth performer to win at least three acting Oscars. At age 82, Best Supporting Actor winner Christopher Plummer also made Oscar history
by becoming the oldest ever performer to win a competitive acting Oscar.
</item 82>

<item 83>
Olympic Channel (American TV channel)
Olympic Channel Launched July 15, 2017 (2017 - 07 - 15) (as the Olympic Channel) Owned by NBC Olympics United States Olympic Committee NBC Sports Group
(NBCUniversal) Picture format 1080i HDTV Slogan Home of Team USA Country United States Language English Broadcast area Nationwide Headquarters New York City,
New York Colorado Springs, Colorado Formerly called Bravo HD+ (2003 -- 2004) Universal HD (2004 -- 2017) Sister channel (s) NBCSN Golf Channel NBC Sports
Regional Networks Website Official website Availability Satellite DirecTV Channel 624 Dish Network Channel 389 Cable Xfinity Channel 1419 Altice USA Channel 225
Available on some cable systems Channel slots vary on each provider IPTV AT&T U-verse Channel 667 (SD) Channel 1667 (HD) Verizon FIOS Channel 91 (SD) Channel
591 (HD) Streaming media Hulu PlayStation Vue Sling TV DirecTV Now YouTube TV Fubo TV Internet Protocol television
</item 83>

<item 84>
Ice hockey at the 2018 Winter Olympics – Men's tournament
The men's tournament in ice hockey at the 2018 Winter Olympics was held in Gangneung, South Korea between 14 and 25 February 2018. Twelve countries qualified
for the tournament; eight of them did so automatically by virtue of their ranking by the International Ice Hockey Federation, one, South Korea, automatically
qualified as hosts, while the three others took part in a qualification tournament.
</item 84>

<item 85>
Lacrosse at the 1932 Summer Olympics
Lacrosse was a demonstration sport at the 1932 Summer Olympics in Los Angeles. Teams from Canada and the United States played three games, with the team from
the United States winning the series 2 games to 1. Games were played in the new Los Angeles Memorial Coliseum in front of large crowds.
</item 85>

<item 86>
1972 Federation Cup (tennis)
The 1972 Federation Cup was the tenth edition of the most important competition between national teams in women's tennis. 31 nations participated in the
tournament, which was held at Ellis Park in Johannesburg, South Africa from 20–25 March. South Africa defeated Great Britain in the final, in what was the first
final not featuring United States or Australia, giving South Africa their first title. South Africa became the first team other than United States or Australia
to win the Fed Cup.
</item 86>

<item 87>
Athletics at the 1908 Summer Olympics – Men's 3 miles team race
The men's 3 miles team race was a unique event featured only at the 1908 Summer Olympics in London. In the team race, each competing nation sent five athletes.
For each heat, the top three athletes from each nation had their placings counted as part of the team score, though good performances by the other two could
also help the team by worsening the scores of other teams. Team scores were arrived at by adding the rankings of the top three runners from the team, with low
scores being desirable. Thus, a team that took the first three places in a heat would receive 1+2+3=6 points, the best possible score.
</item 87>

<item 88>
Jamaica at the 1980 Summer Olympics
Jamaica competed at the 1980 Summer Olympics in Moscow, USSR. 18 competitors, 11 men and 7 women, took part in 15 events in 2 sports. The Russian alphabet and
Japan's participation in the American-led boycott of the games placed it last before the host nation in the Parade of Nations.
</item 88>

<item 89>
Miracle on Ice
The ``Miracle on Ice ''refers to a medal - round game during the men's ice hockey tournament at the 1980 Winter Olympics in Lake Placid, New York, played
between the hosting United States, and the four - time defending gold medalists, the Soviet Union.
</item 89>

<item 90>
Brazil at the 2006 FIFA World Cup
The Brazilian team played until the quarter - finals, where they were defeated by France, finishing the tournament in the fifth place -- for the third time in
history (1954 and 1986 were the previous instances).
</item 90>

<item 91>
Allies of World War II
At the start of the war on 1 September 1939, the Allies consisted of France, Poland and the United Kingdom, as well as their dependent states, such as British
India. Within days they were joined by the independent Dominions of the British Commonwealth: Australia, Canada, New Zealand and South Africa. After the start
of the German invasion of North Europe until the Balkan Campaign, the Netherlands, Belgium, Greece, and Yugoslavia joined the Allies. After first having
cooperated with Germany in invading Poland whilst remaining neutral in the Allied - Axis conflict, the Soviet Union perforce joined the Allies in June 1941
after being invaded by Germany. The United States provided war materiel and money all along, and officially joined in December 1941 after the Japanese attack on
Pearl Harbor. China had already been in a prolonged war with Japan since the Marco Polo Bridge Incident of 1937, but officially joined the Allies in 1941.
</item 91>

<item 92>
North Korea at the Olympics
North Korea (Democratic People's Republic of Korea) first participated at the Olympic Games in 1964, appearing only in the Winter Olympic Games that year. Eight
years later in 1972, the nation first participated at the Summer Olympic Games. Since then, the nation has appeared in every Summer Games, except when North
Korea joined the Soviet - led boycott of the 1984 Summer Olympics, and when they boycotted the 1988 Games in Seoul, South Korea.
</item 92>

<item 93>
Moldova at the 1996 Summer Olympics
Moldova competed in the Summer Olympic Games as an independent nation for the first time at the 1996 Summer Olympics in Atlanta, United States. Previously,
Moldovan athletes competed for the Unified Team at the 1992 Winter Olympics.
</item 93>

<item 94>
Australia at the 2018 Commonwealth Games
Being the host nation, Australia sent a contingent of 474 athletes, participating in all of the 18 sports staged. Though only 469 competed. This was the highest
number of athletes to represent Australia in a Commonwealth Games ever, eclipsing their previous record of 417 athletes at the 2014 Glasgow Commonwealth Games.
Hockey athlete Mark Knowles was the country's flag bearer during the opening ceremony.
</item 94>

<item 95>
Somalia at the 2008 Summer Olympics
Somalia sent a delegation to compete at the 2008 Summer Olympics in Beijing, China. The country's participation at Beijing marked its seventh in the Summer
Olympics since its debut in 1972 Games. The delegation included two track and field athletes: sprinter Samiya Yuusf Omar and long-distance runner Abdinasir Said
Ibrahim. Neither athlete progressed past the first round of their respective competitions. Omar's story, having trained in Mogadishu during the Somali Civil
War, was covered by the media at the time, and later featured in a graphic novel following her death.
</item 95>

<item 96>
2018 Commonwealth Games
More than 4,400 athletes including 300 para-athletes from 71 Commonwealth Games Associations took part in the event. The Gambia which withdrew its membership
from the Commonwealth of Nations and Commonwealth Games Federation in 2013, was readmitted on 31 March 2018 and participated in the event. With 275 sets of
medals, the games featured 19 Commonwealth sports, including beach volleyball, para triathlon and women's rugby sevens. These sporting events took place at 14
venues in the host city, two venues in Brisbane and one venue each in Cairns and Townsville.
</item 96>

<item 97>
United States men's national basketball team
United States 2019 FIBA World Cup FIBA ranking 1 (28 February 2018) Joined FIBA 1934 FIBA zone FIBA Americas National federation USA Basketball Coach Jeff Van
Gundy: FIBA AmeriCup FIBA World Cup Qualifiers Gregg Popovich: FIBA World Cup Olympic Games Nickname (s) Team USA Olympic Games Appearances 18 Medals Gold:
(1936, 1948, 1952, 1956, 1960, 1964, 1968, 1976, 1984, 1992, 1996, 2000, 2008, 2012, 2016) Silver: (1972) Bronze: (1988, 2004) FIBA World Cup Appearances 17
Medals Gold: (1954, 1986, 1994, 2010, 2014) Silver: (1950, 1959, 1982) Bronze: (1974, 1990, 1998,
</item 97>

<item 98>
2008 European Rowing Championships
The 2008 European Rowing Championships were held at the Schinias Olympic Rowing and Canoeing Centre, Marathon, Greece, between 16 and 20 September 2008. They
were the 2nd annual event after the decision made in May 2006 by the FISA to re-establish the European Rowing Championships.
</item 98>

<item 99>
History of Indian football
Football was introduced to India by British soldiers in the mid-nineteenth century. It spread because of the efforts of Nagendra Prasad Sarbadhikari. In 1888
the Durand Cup was founded by then India's Foreign Secretary, Mortimer Durand at Simla, India. The Durand Cup is the third oldest football competition behind
the FA Cup and the Scottish Cup. It was initiated, as a recreation for British troops stationed in India. Royal Scots Fusiliers won the first edition of the cup
by beating Highland Light Infantry 2 -- 1 in the Final. In 1893 the IFA Shield was founded as the fourth oldest trophy in the world. Calcutta, then capital of
British India, soon became the hub of Indian football. Sarada FC was the oldest Indian football club.
</item 99>
=== END ITEM id=5b655559fc4861a8 ===
