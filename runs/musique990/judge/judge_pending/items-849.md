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

=== ITEM id=70a95f8c9231daf5 ===
Gold sentences and facts:
Sentence 0: Ethella Chupryk (Hungarian: Etelka Csuprik, Ukrainian: Етелла Чуприк, "Etella Chupryk", born 1964) is a Ukrainian pianist and Assistant Professor of piano at the Mykola Lysenko National Music Academy in Lviv, Ukraine.
  Fact 0.0: Ethella Chupryk's Hungarian name is Etelka Csuprik.
  Fact 0.1: Ethella Chupryk's Ukrainian name is Етелла Чуприк.
  Fact 0.2: Ethella Chupryk is also spelled Etella Chupryk.
  Fact 0.3: Ethella Chupryk was born in 1964.
  Fact 0.4: Ethella Chupryk is a Ukrainian pianist.
  Fact 0.5: Ethella Chupryk is an Assistant Professor of piano.
  Fact 0.6: Ethella Chupryk is an Assistant Professor of piano at the Mykola Lysenko National Music Academy.
  Fact 0.7: The Mykola Lysenko National Music Academy is in Lviv, Ukraine.
Sentence 1: In late February, large public rallies took place in Kiev to protest the election laws, on the eve of the March 26 elections to the USSR Congress of People's Deputies, and to call for the resignation of the first secretary of the Communist Party of Ukraine, Volodymyr Scherbytsky, lampooned as "the mastodon of stagnation." The demonstrations coincided with a visit to Ukraine by Soviet President Gorbachev. On February 26, 1989, between 20,000 and 30,000 people participated in an unsanctioned ecumenical memorial service in Lviv, marking the anniversary of the death of 19th Century Ukrainian artist and nationalist Taras Shevchenko.
  Fact 1.0: In late February, large public rallies took place in Kiev.
  Fact 1.1: The rallies protested the election laws.
  Fact 1.2: The rallies took place on the eve of the March 26 elections to the USSR Congress of People's Deputies.
  Fact 1.3: The rallies called for the resignation of Volodymyr Scherbytsky.
  Fact 1.4: Volodymyr Scherbytsky was the first secretary of the Communist Party of Ukraine.
  Fact 1.5: Volodymyr Scherbytsky was lampooned as "the mastodon of stagnation."
  Fact 1.6: The demonstrations coincided with a visit to Ukraine by Soviet President Gorbachev.
  Fact 1.7: On February 26, 1989, between 20,000 and 30,000 people participated in an unsanctioned ecumenical memorial service in Lviv.
  Fact 1.8: The Lviv memorial service marked the anniversary of the death of Taras Shevchenko.
  Fact 1.9: Taras Shevchenko was a 19th century Ukrainian artist and nationalist.
Sentence 2: On the night of December 25, 1991, at 7:32 p.m. Moscow time, after Gorbachev left the Kremlin, the Soviet flag was lowered for the last time, and the Russian tricolor was raised in its place, symbolically marking the end of the Soviet Union. The next day, December 26, 1991, the Council of Republics, the upper chamber of the Union's Supreme Soviet, issued a formal Declaration recognizing that the Soviet Union had ceased to exist as a state and subject of international law, and voted both itself and the Soviet Union out of existence (the other chamber of the Supreme Soviet, the Council of the Union, had been unable to work since December 12, 1991, when the recall of the Russian deputies left it without a quorum). The following day Yeltsin moved into Gorbachev's former office, though the Russian authorities had taken over the suite two days earlier. By December 31, 1991, the few remaining Soviet institutions that had not been taken over by Russia ceased operation, and individual republics assumed the central government's role.
  Fact 2.0: On the night of December 25, 1991, at 7:32 p.m. Moscow time, after Gorbachev left the Kremlin, the Soviet flag was lowered for the last time.
  Fact 2.1: On the night of December 25, 1991, the Russian tricolor was raised in place of the Soviet flag.
  Fact 2.2: The lowering of the Soviet flag symbolically marked the end of the Soviet Union.
  Fact 2.3: On December 26, 1991, the Council of Republics, the upper chamber of the Union's Supreme Soviet, issued a formal Declaration.
  Fact 2.4: The Declaration recognized that the Soviet Union had ceased to exist as a state and subject of international law.
  Fact 2.5: The Council of Republics voted both itself and the Soviet Union out of existence.
  Fact 2.6: The Council of the Union, the other chamber of the Supreme Soviet, had been unable to work since December 12, 1991.
  Fact 2.7: The Council of the Union became unable to work on December 12, 1991, when the recall of the Russian deputies left it without a quorum.
  Fact 2.8: Yeltsin moved into Gorbachev's former office the day after the Declaration.
  Fact 2.9: The Russian authorities had taken over that suite two days before Yeltsin moved in.
  Fact 2.10: By December 31, 1991, the few remaining Soviet institutions that had not been taken over by Russia ceased operation.
  Fact 2.11: Individual republics assumed the central government's role.

Retrieved items:
<item 1>
Josip Broz Tito
Tito's visits to the United States avoided most of the Northeast due to large minorities of Yugoslav emigrants bitter about communism in Yugoslavia. Security
for the state visits was usually high to keep him away from protesters, who would frequently burn the Yugoslav flag. During a visit to the United Nations in the
late 1970s emigrants shouted "Tito murderer" outside his New York hotel, for which he protested to United States authorities.
</item 1>

<item 2>
Anatoly Chubais
Anatoly Borisovich Chubais (; born 16 June 1955) is a Russian politician and businessman of Russian and Jewish origin who was responsible for privatization in
Russia as an influential member of Boris Yeltsin's administration in the early 1990s. During this period, he was a key figure in introducing market economy and
the principles of private ownership to Russia after the fall of the Soviet Union.
</item 2>

<item 3>
Josip Broz Tito
On 7 April 1963, the country changed its official name to the Socialist Federal Republic of Yugoslavia. Reforms encouraged private enterprise and greatly
relaxed restrictions on freedom of speech and religious expression. Tito subsequently went on a tour of the Americas. In Chile, two government ministers
resigned over his visit to that country. In the autumn of 1960 Tito met President Dwight D. Eisenhower at the United Nations General Assembly meeting. Tito and
Eisenhower discussed a range of issues from arms control to economic development. When Eisenhower remarked that Yugoslavia's neutralism was "neutral on his
side", Tito replied that neutralism did not imply passivity but meant "not taking sides".
</item 3>

<item 4>
Tolyatti
The construction of the Kuybyshev Dam and Hydroelectric Station on the Volga River in the 1950s created the Kuybyshev Reservoir, which covered the existing
location of the city, and it was completely rebuilt on a new site. In 1964, the city was renamed Tolyatti (after Palmiro Togliatti, the longest-serving
secretary of the Italian Communist Party).
</item 4>

<item 5>
Palace of the Soviets
The Palace of the Soviets (, "Dvorets Sovetov") was a project to construct an administrative center and a congress hall in Moscow, Russian SFSR, Soviet Union
(present-day Russian Federation) near the Kremlin, on the site of the demolished Cathedral of Christ the Saviour. The architectural contest for the Palace of
the Soviets (1931–1933) was won by Boris Iofan's neoclassical concept, subsequently revised by Iofan, Vladimir Shchuko and Vladimir Gelfreikh into a skyscraper.
If built, it would have become the world's tallest structure of its time. Construction started in 1937, and was terminated by the German invasion in 1941. In
1941–1942, its steel frame was disassembled for use in fortifications and bridges. Construction was never resumed. In 1958, the foundations of the Palace were
converted into what would become the world's largest open-air swimming pool, the Moskva Pool. The Cathedral was rebuilt in 1995–2000.
</item 5>

<item 6>
East Prussia
After the expulsion of the German population ethnic Russians, Belarusians, and Ukrainians were settled in the northern part. In the Soviet part of the region, a
policy of eliminating all remnants of German history was pursued. All German place names were replaced by new Russian names. The exclave was a military zone,
which was closed to foreigners; Soviet citizens could only enter with special permission. In 1967 the remnants of Königsberg Castle were demolished on the
orders of Leonid Brezhnev to make way for a new "House of the Soviets".
</item 6>

<item 7>
Dissolution of the Soviet Union
The six Warsaw Pact countries of Eastern Europe, while nominally independent, were widely recognized in the international community as the Soviet satellite
states. All had been occupied by the Soviet Red Army in 1945, had Soviet-style socialist states imposed upon them, and had very restricted freedom of action in
either domestic or international affairs. Any moves towards real independence were suppressed by military force – in the Hungarian Revolution of 1956 and the
Prague Spring in 1968. Gorbachev abandoned the oppressive and expensive Brezhnev Doctrine, which mandated intervention in the Warsaw Pact states, in favor of
non-intervention in the internal affairs of allies – jokingly termed the Sinatra Doctrine in a reference to the Frank Sinatra song "My Way".
</item 7>

<item 8>
Dissolution of the Soviet Union
In late February, large public rallies took place in Kiev to protest the election laws, on the eve of the March 26 elections to the USSR Congress of People's
Deputies, and to call for the resignation of the first secretary of the Communist Party of Ukraine, Volodymyr Scherbytsky, lampooned as "the mastodon of
stagnation." The demonstrations coincided with a visit to Ukraine by Soviet President Gorbachev. On February 26, 1989, between 20,000 and 30,000 people
participated in an unsanctioned ecumenical memorial service in Lviv, marking the anniversary of the death of 19th Century Ukrainian artist and nationalist Taras
Shevchenko.
</item 8>

<item 9>
German reunification
Horst Teltschik, Kohl's foreign policy advisor, later recalled that Germany would have paid ``100 billion deutschmarks ''if the Soviets demanded it. The USSR
did not make such great demands, however, with Gorbachev stating in February 1990 that`` The Germans must decide for themselves what path they choose to
follow''. In May 1990 he repeated his remark in the context of NATO membership while meeting Bush, amazing both the Americans and Germans. This removed the last
significant roadblock to Germany being free to choose its international alignments, though Kohl made no secret that he intended for the reunified Germany to
inherit West Germany's seats in NATO and the EC.
</item 9>

<item 10>
Occupation of Gori
The Occupation of Gori was the military occupation of Gori and its surrounding areas by Russian military forces, which started on 13 August 2008 as part of the
Russo-Georgian War, and ended with the withdrawal of Russian units from the city on 22 August 2008.
</item 10>

<item 11>
Estonia
In 1989, during the "Singing Revolution", in a landmark demonstration for more independence, more than two million people formed a human chain stretching
through Lithuania, Latvia and Estonia, called the Baltic Way. All three nations had similar experiences of occupation and similar aspirations for regaining
independence. The Estonian Sovereignty Declaration was issued on 16 November 1988. On 20 August 1991, Estonia declared formal independence during the Soviet
military coup attempt in Moscow, reconstituting the pre-1940 state. The Soviet Union recognised the independence of Estonia on 6 September 1991. The first
country to diplomatically recognise Estonia's reclaimed independence was Iceland. The last units of the Russian army left on 31 August 1994.
</item 11>

<item 12>
List of leaders of the Soviet Union
Under the 1977 Constitution of the Union of Soviet Socialist Republics (USSR), the Chairman of the Council of Ministers was the head of government and the
Chairman of the Presidium of the Supreme Soviet was the head of state. The office of the Chairman of the Council of Ministers was comparable to a prime minister
in the First World, whereas the office of the Chairman of the Presidium was comparable to a president in the First World. In the Soviet Union's seventy - year
history there was no official leader of the Soviet Union office, but during most of that era there was a de facto top leader who usually led the country through
the office of the Premier or the office of the General Secretary of the Communist Party of the Soviet Union (CPSU). In the ideology of Vladimir Lenin the head
of the Soviet state was a collegiate body of the vanguard party (see What Is to Be Done?).
</item 12>

<item 13>
Federalism
The post-Imperial nature of Russian subdivision of government changed towards a generally autonomous model which began with the establishment of the USSR (of
which Russia was governed as part). It was liberalized in the aftermath of the Soviet Union, with the reforms under Boris Yeltsin preserving much of the Soviet
structure while applying increasingly liberal reforms to the governance of the constituent republics and subjects (while also coming into conflict with Chechen
secessionist rebels during the Chechen War). Some of the reforms under Yeltsin were scaled back by Vladimir Putin.
</item 13>

<item 14>
Slavs
Because of the vastness and diversity of the territory occupied by Slavic people, there were several centers of Slavic consolidation. In the 19th century,
Pan-Slavism developed as a movement among intellectuals, scholars, and poets, but it rarely influenced practical politics and did not find support in some
nations that had Slavic origins. Pan-Slavism became compromised when the Russian Empire started to use it as an ideology justifying its territorial conquests in
Central Europe as well as subjugation of other ethnic groups of Slavic origins such as Poles and Ukrainians, and the ideology became associated with Russian
imperialism. The common Slavic experience of communism combined with the repeated usage of the ideology by Soviet propaganda after World War II within the
Eastern bloc (Warsaw Pact) was a forced high-level political and economic hegemony of the USSR dominated by Russians. A notable political union of the 20th
century that covered most South Slavs was Yugoslavia, but it ultimately broke apart in the 1990s along with the Soviet Union.
</item 14>

<item 15>
2008 Summer Olympics torch relay
Xinhua and CCTV quoted relay spectators who condemned the protests, to a greater extent than most Western media, but did not quote any alternate viewpoints,
providing no coverage of support for the protests by some ordinary citizens in Western countries. It quoted athletes who expressed pride at taking part in the
relays, to a greater extent than Western media, but not those who, like Marie-José Pérec, expressed understanding and support for the protestors. The Beijing
Organising Committee for the Games mentioned the "smiling faces of the elderly, children and the artists on the streets", of cheering and supportive Londoners.
Xinhua said that protesters were "radicals" who "trampled human rights" and whose activities were condemned by "the people of the world who cordially love the
Olympic spirit".
</item 15>

<item 16>
2008 Summer Olympics torch relay
Thailand: The April 18 relay through Bangkok was the Olympic flame's first visit to Thailand. The relay covered just over 10 km, and included Bangkok's
Chinatown. The torch was carried past Democracy Monument, Chitralada Palace and a number of other city landmarks. M.R. Narisa Chakrabongse, Green World
Foundation (GWF) chairwoman, withdrew from the torch-running ceremony, protesting against China's actions in Tibet. Several hundred protesters were present,
along with Olympic supporters. Thai authorities threatened to arrest foreign protesters and ban them from future entry into Thailand. A coalition of Thai human
rights groups announced that it would organise a "small demonstration" during the relay, and several hundred people did indeed take part in protests, facing
Beijing supporters. Intended torchbearer Mom Rajawongse Narissara Chakrabongse boycotted the relay, to protest against China's actions in Tibet. In Bangkok,
students told the media that the Chinese Embassy provided them with transportation and gave them shirts to wear.
</item 16>

<item 17>
Dissolution of the Soviet Union
This liberalization, however, fostered nationalist movements and ethnic disputes within the Soviet Union. It also led indirectly to the revolutions of 1989, in
which Soviet-imposed communist regimes of the Warsaw Pact were peacefully toppled (Romania excepted), which in turn increased pressure on Gorbachev to introduce
greater democracy and autonomy for the Soviet Union's constituent republics. Under Gorbachev's leadership, the Communist Party of the Soviet Union in 1989
introduced limited competitive elections to a new central legislature, the Congress of People's Deputies (although the ban on other political parties was not
lifted until 1990).
</item 17>

<item 18>
Dissolution of the Soviet Union
On the night of December 25, 1991, at 7:32 p.m. Moscow time, after Gorbachev left the Kremlin, the Soviet flag was lowered for the last time, and the Russian
tricolor was raised in its place, symbolically marking the end of the Soviet Union. The next day, December 26, 1991, the Council of Republics, the upper chamber
of the Union's Supreme Soviet, issued a formal Declaration recognizing that the Soviet Union had ceased to exist as a state and subject of international law,
and voted both itself and the Soviet Union out of existence (the other chamber of the Supreme Soviet, the Council of the Union, had been unable to work since
December 12, 1991, when the recall of the Russian deputies left it without a quorum). The following day Yeltsin moved into Gorbachev's former office, though the
Russian authorities had taken over the suite two days earlier. By December 31, 1991, the few remaining Soviet institutions that had not been taken over by
Russia ceased operation, and individual republics assumed the central government's role.
</item 18>

<item 19>
KVN
For more than 20 years TV broadcasts of KVN games receive the highest ratings in Russia. The popularity of the game is so high that even politicians use it as
an opportunity to gain extra points, Boris Yeltsin, Vladimir Putin and Dmitry Medvedev attended games played before the elections. The game of KVN helps in
interstate relationships. The CIS–Israel game broadcast on September 19, 1992 helped in warming up relationships between the two countries (mostly on Russia's
side). KVN became part of the culture, illustrated by the fact that it became a game of choice in Russian-speaking communities around the globe.
</item 19>

<item 20>
Ethella Chupryk
Ethella Chupryk (Hungarian: Etelka Csuprik, Ukrainian: Етелла Чуприк, "Etella Chupryk", born 1964) is a Ukrainian pianist and Assistant Professor of piano at
the Mykola Lysenko National Music Academy in Lviv, Ukraine.
</item 20>

<item 21>
Molotov–Ribbentrop Pact
When anti-German demonstrations erupted in Prague, Czechoslovakia, the Comintern ordered the Czech Communist Party to employ all of its strength to paralyze
"chauvinist elements." Moscow soon forced the Communist Parties of France and Great Britain to adopt an anti-war position. On 7 September, Stalin called Georgi
Dimitrov,[clarification needed] and the latter sketched a new Comintern line on the war. The new line—which stated that the war was unjust and imperialist—was
approved by the secretariat of the Communist International on 9 September. Thus, the various western Communist parties now had to oppose the war, and to vote
against war credits. Although the French Communists had unanimously voted in Parliament for war credits on 2 September and on 19 September declared their
"unshakeable will" to defend the country, on 27 September the Comintern formally instructed the party to condemn the war as imperialist. By 1 October the French
Communists advocated listening to German peace proposals, and Communist leader Maurice Thorez deserted from the French Army on 4 October and fled to Russia.
Other Communists also deserted from the army.
</item 21>

<item 22>
Dissolution of the Soviet Union
On December 7, 1989, the Communist Party of Lithuania under the leadership of Algirdas Brazauskas, split from the Communist Party of the Soviet Union and
abandoned its claim to have a constitutional ``leading role ''in politics. A smaller loyalist faction of the Communist Party, headed by hardliner Mykolas
Burokevičius, was established and remained affiliated with the CPSU. However, Lithuania's governing Communist Party was formally independent from Moscow's
control -- a first for Soviet Republics and a political earthquake that prompted Gorbachev to arrange a visit to Lithuania the following month in a futile
attempt to bring the local party back under control. The following year, the Communist Party lost power altogether in multiparty parliamentary elections which
had caused Vytautas Landsbergis to become the first non-Communist president of Lithuania since its forced incorporation into the USSR.
</item 22>

<item 23>
Josip Broz Tito
In 1968, Tito offered Czechoslovak leader Alexander Dubček to fly to Prague on three hours notice if Dubček needed help in facing down the Soviets. In April
1969, Tito removed generals Ivan Gošnjak and Rade Hamović in the aftermath of the invasion of Czechoslovakia due to the unpreparedness of the Yugoslav army to
respond to a similar invasion of Yugoslavia.
</item 23>

<item 24>
Leonid Brezhnev
In domestic affairs, he presided over a steady decline in morale, marked by corruption, inefficiency, and rapidly widening weakness in technological advances,
especially computers. Nevertheless he was a force for political stability inside the Kremlin, maintaining his power despite his rapidly declining health after
1975.
</item 24>

<item 25>
Imperialism
Some scholars hold that the Soviet Union was a hybrid entity containing elements common to both multinational empires and nation states. It has also been argued
that the USSR practiced colonialism as did other imperial powers and was carrying on the old Russian tradition of expansion and control. Mao Zedong once argued
that the Soviet Union had itself become an imperialist power while maintaining a socialist façade. Moreover, the ideas of imperialism were widely spread in
action on the higher levels of government. Non Russian Marxists within the Russian Federation and later the USSR, like Sultan Galiev and Vasyl Shakhrai,
considered the Soviet Regime a renewed version of the Russian imperialism and colonialism.
</item 25>

<item 26>
History of Latvia
Seven months later, the Soviet foreign minister Vyacheslav Molotov accused the Baltic states of conspiracy against the Soviet Union. On June 16, 1940,
threatening an invasion, Soviet Union issued an ultimatum demanding that the government be replaced and that an unlimited number of Soviet troops be admitted.
Knowing that the Red Army had entered Lithuania a day before, that its troops were massed along the eastern border and mindful of the Soviet military bases in
Western Latvia, the government acceded to the demands, and Soviet troops occupied the country on June 17. Staged elections were held July 14 -- 15, 1940, whose
results were announced in Moscow 12 hours before the polls closed; Soviet documents show the election results were forged. The newly elected ``People's Assembly
''declared Latvia a Socialist Soviet Republic and applied for admission into the Soviet Union on July 21. Latvia was incorporated into the Soviet Union on
August 5, 1940. Latvian diplomatic service continued to function in exile while the republic was under the Soviet control.
</item 26>

<item 27>
Hainan Island incident
The EP-3 was operating about away from the PRC island province of Hainan, and about away from the Chinese military installation in the Paracel Islands, when it
was intercepted by two J-8 fighters. A collision between the EP-3 and one of the J-8s caused the death of a PRC pilot, and the EP-3 was forced to make an
emergency landing on Hainan. The 24 crew members were detained and interrogated by the Chinese authorities until a statement was delivered by the United States
government regarding the incident. The exact phrasing of this document was intentionally ambiguous and allowed both countries to save face while defusing a
potentially volatile situation between militarily strong regional states.
</item 27>

<item 28>
Imperialism
Trotsky, and others, believed that the revolution could only succeed in Russia as part of a world revolution. Lenin wrote extensively on the matter and famously
declared that Imperialism was the highest stage of capitalism. However, after Lenin's death, Joseph Stalin established 'socialism in one country' for the Soviet
Union, creating the model for subsequent inward looking Stalinist states and purging the early Internationalist elements. The internationalist tendencies of the
early revolution would be abandoned until they returned in the framework of a client state in competition with the Americans during the Cold War. With the
beginning of the new era, the after Stalin period called the "thaw", in the late 1950s, the new political leader Nikita Khrushchev put even more pressure on the
Soviet-American relations starting a new wave of anti-imperialist propaganda. In his speech on the UN conference in 1960, he announced the continuation of the
war on imperialism, stating that soon the people of different countries will come together and overthrow their imperialist leaders. Although the Soviet Union
declared itself anti-imperialist, critics argue that it exhibited tendencies common to historic empires.
</item 28>

<item 29>
1989 Tiananmen Square protests
Party and government leaders Name Position (s) in 1989 Deng Xiaoping Chairman of the Central Military Commission; de facto ``paramount leader ''Chen Yun
Chairman of the CPC Central Advisory Commission Zhao Ziyang General Secretary of the Communist Party of China First Vice-Chairman of the Central Military
Commission Li Peng Premier of the People's Republic of China Qiao Shi Secretary of the CPC Central Commission for Discipline Inspection Secretary of the CPC
Political and Legislative Affairs Committee Hu Qili First Secretary of the Secretariat of the Communist Party Yao Yilin First Vice Premier of the People's
Republic of China Yang Shangkun President of the People's Republic of China Vice-Chairman of the Central Military Commission Li Xiannian Chairman of the
Conference National Committee Wan Li Chairman of the Congress Standing Committee Wang Zhen Vice President of the People's Republic of China Jiang Zemin
Communist Party Shanghai Municipal Secretary Li Ximing Communist Party Beijing Municipal Secretary Zhu Rongji Mayor of Shanghai Chen Xitong Mayor of Beijing Hu
Jintao Communist Party Tibet Regional Secretary Wen Jiabao Chief of the General Office of the Communist Party of China Bold text indicates membership in the
Politburo Standing Committee Italics text indicates Great Eminent Officials
</item 29>

<item 30>
Zhdanov Doctrine
The Zhdanov Doctrine (also called Zhdanovism or Zhdanovshchina; ) was a Soviet cultural doctrine developed by Central Committee secretary Andrei Zhdanov in
1946. It proposed that the world was divided into two camps: the "imperialistic", headed by the United States; and "democratic", headed by the Soviet Union. The
main principle of the Zhdanov doctrine was often summarized by the phrase "The only conflict that is possible in Soviet culture is the conflict between good and
best". Zhdanovism soon became a Soviet cultural policy, meaning that Soviet artists, writers and intelligentsia in general had to conform to the party line in
their creative works. Under this policy, artists who failed to comply with the government's wishes risked persecution. The policy remained in effect until the
death of Joseph Stalin in 1953.
</item 30>

<item 31>
Oleg Petrovich Orlov
Oleg Petrovich Orlov (born April 4, 1953 in Moscow) is a biologist, participator in post-soviet human rights movements in Russia, chairman of the Board of Human
Rights Center “Memorial,” executive board member of the Center's International, Historic-Educational Society. From 2004-2006 was in the President of the Russian
Federation's council for the development of civil society and human rights institutions. Laureate of the “For Freedom of Thought” award, given in honor of
Andrei Sakharov (2009). Member of the federal political council movement “Solidarity.”
</item 31>

<item 32>
Modern history
The Russian Civil War was a multi-party war that occurred within the former Russian Empire after the Russian provisional government collapsed and the Soviets
under the domination of the Bolshevik party assumed power, first in Petrograd (St. Petersburg) and then in other places. In the wake of the October Revolution,
the old Russian Imperial Army had been demobilized; the volunteer-based Red Guard was the Bolsheviks' main military force, augmented by an armed military
component of the Cheka, the Bolshevik state security apparatus. There was an instituted mandatory conscription of the rural peasantry into the Red Army.
Opposition of rural Russians to Red Army conscription units was overcome by taking hostages and shooting them when necessary in order to force compliance.
Former Tsarist officers were utilized as "military specialists" (voenspetsy), taking their families hostage in order to ensure loyalty. At the start of the war,
three-fourths of the Red Army officer corps was composed of former Tsarist officers. By its end, 83% of all Red Army divisional and corps commanders were
ex-Tsarist soldiers.
</item 32>

<item 33>
Czech Republic
Czechoslovakia remained the only democracy in this part of Europe in the interwar period. However, the Czech part of Czechoslovakia was occupied by Germany in
World War II, while the Slovak region became the Slovak Republic; Czechoslovakia was liberated in 1945 by the armies of the Soviet Union and the United States.
The Czech country lost the majority of its German - speaking inhabitants after they were expelled following the war. The Communist Party of Czechoslovakia won
the 1946 elections and after the 1948 coup d'état, Czechoslovakia became a one - party communist state under Soviet influence. In 1968, increasing
dissatisfaction with the regime culminated in a reform movement known as the Prague Spring, which ended in a Soviet - led invasion. Czechoslovakia remained
occupied until the 1989 Velvet Revolution, when the communist regime collapsed and market economy was reintroduced. On 1 January 1993, Czechoslovakia peacefully
dissolved, with its constituent states becoming the independent states of the Czech Republic and Slovakia. The Czech Republic joined NATO in 1999 and the EU in
2004.
</item 33>

<item 34>
Iran
On November 4, 1979, a group of students seized the United States Embassy and took the embassy with 52 personnel and citizens hostage, after the United States
refused to return Mohammad Reza Pahlavi to Iran to face trial in the court of the new regime. Attempts by the Jimmy Carter administration to negotiate for the
release of the hostages, and a failed rescue attempt, helped force Carter out of office and brought Ronald Reagan to power. On Jimmy Carter's final day in
office, the last hostages were finally set free as a result of the Algiers Accords.
</item 34>

<item 35>
Dissolution of the Soviet Union
On September 30, 1989, thousands of Belorussians, denouncing local leaders, marched through Minsk to demand additional cleanup of the 1986 Chernobyl disaster
site in Ukraine. Up to 15,000 protesters wearing armbands bearing radioactivity symbols and carrying the banned red-and-white Belorussian national flag filed
through torrential rain in defiance of a ban by local authorities. Later, they gathered in the city center near the government's headquarters, where speakers
demanded resignation of Yefrem Sokolov, the republic's Communist Party leader, and called for the evacuation of half a million people from the contaminated
zones.
</item 35>

<item 36>
Dissolution of the Soviet Union
In mid-November The Shevchenko Ukrainian Language Society was officially registered. On November 19, 1989, a public gathering in Kiev attracted thousands of
mourners, friends and family to the reburial in Ukraine of three inmates of the infamous Gulag Camp No. 36 in Perm in the Ural Mountains: human-rights activists
Vasyl Stus, Oleksiy Tykhy, and Yuriy Lytvyn. Their remains were reinterred in Baikove Cemetery. On November 26, 1989, a day of prayer and fasting was proclaimed
by Cardinal Myroslav Lubachivsky, thousands of faithful in western Ukraine participated in religious services on the eve of a meeting between Pope John Paul II
and Soviet President Gorbachev. On November 28, 1989, the Ukrainian SSR's Council for Religious Affairs issued a decree allowing Ukrainian Catholic
congregations to register as legal organizations. The decree was proclaimed on December 1, coinciding with a meeting at the Vatican between the pope and the
Soviet president.
</item 36>

<item 37>
Chelyabinsk
Chelyabinsk () is a city and the administrative center of Chelyabinsk Oblast, Russia, located in the northeast of the oblast, south of Yekaterinburg, just to
the east of the Ural Mountains, on the Miass River, on the border of Europe and Asia. Population:
</item 37>

<item 38>
Australia Day 2012 protests
The Australia Day Protests of 2012 began with a commemoration at the Aboriginal Tent Embassy in Canberra to mark its 40th Anniversary and culminated in a
security scare which saw the Prime Minister and Opposition Leader of Australia escorted from a nearby Canberra venue amidst rowdy protesters. The protesters had
been advised of the leaders' whereabouts and misinformed of a statement by the opposition leader in relation to the Tent Embassy by a union official who had
received information about Abbott's statement and whereabouts from the prime minister's office.
</item 38>

<item 39>
Russian Soviet Federative Socialist Republic
The Russian SFSR was controlled by the Communist Party of the Soviet Union, until the abortive 1991 August coup, which prompted President Yeltsin to suspend the
recently created Communist Party of the Russian Soviet Federative Socialist Republic.
</item 39>

<item 40>
Soviet Union–United States relations
The relations between the United States of America and the Union of Soviet Socialist Republics (1922 -- 1991) succeeded the previous relations from 1776 to 1917
and predate today's relations that began in 1992. Full diplomatic relations between the two countries were established late due to mutual hostility. During
World War II, the two countries were briefly allies. At the end of the war, the first signs of post-war mistrust and hostility began to appear between the two
countries, escalating into the Cold War; a period of tense hostile relations, with periods of détente.
</item 40>

<item 41>
Yuri Chesnokov (volleyball)
Yuri Borisovich Chesnokov (; January 22, 1933 – May 30, 2010) was a Russian volleyball player who competed for the Soviet Union in the 1964 Summer Olympics. He
was born in Moscow.
</item 41>

<item 42>
Sevastopol International Airport
The airfield was first constructed in June 1941, during the third year of World War II. Initially it housed a military fighter aviation unit. Constructed
without a hardened runway, after the war the airfield received a concrete runway, but remained exclusively in use by the military. During the second half of the
1980s, after Mikhail Gorbachev came to power, the airfield was significantly increased and improved, as the airfield was to be used by him when travelling to
the presidential dacha on the southern coast of the Crimea, near the cape of Foros. Subsequently, it was also allowed to use the airfield for civilian purposes.
</item 42>

<item 43>
Modern history
The Soviet Union created the Eastern Bloc of countries that it occupied, annexing some as Soviet Socialist Republics and maintaining others as satellite states
that would later form the Warsaw Pact. The United States and various western European countries began a policy of "containment" of communism and forged myriad
alliances to this end, including NATO. Several of these western countries also coordinated efforts regarding the rebuilding of western Europe, including western
Germany, which the Soviets opposed. In other regions of the world, such as Latin America and Southeast Asia, the Soviet Union fostered communist revolutionary
movements, which the United States and many of its allies opposed and, in some cases, attempted to "roll back". Many countries were prompted to align themselves
with the nations that would later form either NATO or the Warsaw Pact, though other movements would also emerge.
</item 43>

<item 44>
Leonid Brezhnev
Leonid Ilyich Brezhnev (; Russian: Леони́д Ильи́ч Бре́жнев, IPA: [lʲɪɐˈnʲid ɪˈlʲjidʑ ˈbrʲeʐnʲɪf] (listen); Ukrainian: Леоні́д Іллі́ч Бре́жнєв, 19 December 1906
(O.S. 6 December) – 10 November 1982) was a Soviet politician. The fifth leader of the Soviet Union, he was General Secretary of the Central Committee of the
governing Communist Party of the Soviet Union (CPSU) from 1964 until his death in 1982. Ideologically, he was a Marxist-Leninist. He presided over the Soviet
Union's greatest involvement in world affairs, including détente with the West. But he also increasingly confronted the Sino-Soviet split, which divided and
weakened communist parties across the world.
</item 44>

<item 45>
Warsaw Pact
On 25 February 1991, the Warsaw Pact was declared disbanded at a meeting of defense and foreign ministers from remaining Pact countries meeting in Hungary. On 1
July 1991, in Prague, the Czechoslovak President Václav Havel formally ended the 1955 Warsaw Treaty Organization of Friendship, Cooperation, and Mutual
Assistance and so disestablished the Warsaw Treaty after 36 years of military alliance with the USSR. In fact, the treaty was de facto disbanded in December
1989 during the violent revolution in Romania, which toppled the communist government, without military intervention form other member states. The USSR
disestablished itself in December 1991.
</item 45>

<item 46>
Stozhary
Festival Stozhary is the international actors film festival which takes place in Kiev, Ukraine. The name of the festival is an Old Slavonic counterpart for the
asterism of Pleiades. In the mythology of ancient Greece Pleiads were the 7 beautiful daughters of the Titan Atlas and the sea-nymph Pleione. Turned into 7
birds by Zeus they later became 7 bright stars, which formed beautiful constellation.
</item 46>

<item 47>
Tiananmen Incident
The Tiananmen Incident took place on 5 April 1976, at Tiananmen Square in Beijing, China. The incident occurred on the traditional day of mourning, the Qingming
Festival, after the Nanjing Incident, and was triggered by the death of Premier Zhou Enlai earlier that year. Some people strongly disapproved of the removal of
the displays of mourning, and began gathering in the Square to protest against the central authorities, then largely under the auspices of the Gang of Four, who
ordered the Square to be cleared.
</item 47>

<item 48>
Molotov–Ribbentrop Pact
On 22 August, one day after the talks broke down with France and Britain, Moscow revealed that Ribbentrop would visit Stalin the next day. This happened while
the Soviets were still negotiating with the British and French missions in Moscow. With the Western nations unwilling to accede to Soviet demands, Stalin
instead entered a secret Nazi–Soviet pact. On 24 August a 10-year non-aggression pact was signed with provisions that included: consultation, arbitration if
either party disagreed, neutrality if either went to war against a third power, no membership of a group "which is directly or indirectly aimed at the other".
</item 48>

<item 49>
1980 Summer Olympics boycott
The 1980 Summer Olympics boycott was one part of a number of actions initiated by the United States to protest the Soviet invasion of Afghanistan. The Soviet
Union, which hosted the 1980 Summer Olympics, and other countries would later boycott the 1984 Summer Olympics in Los Angeles.
</item 49>

<item 50>
Moscow Kremlin
The Moscow Kremlin (Russian: Моско́вский Кремль, tr. Moskovskiy Kreml, IPA: (mɐˈskofskjɪj krjemlj)), usually referred to as the Kremlin, is a fortified complex
at the heart of Moscow, overlooking the Moskva River to the south, Saint Basil's Cathedral and Red Square to the east, and the Alexander Garden to the west. It
is the best known of the kremlins (Russian citadels) and includes five palaces, four cathedrals, and the enclosing Kremlin Wall with Kremlin towers. Also within
this complex is the Grand Kremlin Palace that was formerly the tsar's Moscow residence. The complex serves as the official residence of the President of the
Russian Federation.
</item 50>
=== END ITEM id=70a95f8c9231daf5 ===

=== ITEM id=6645fd317ab49f23 ===
Gold sentences and facts:
Sentence 0: Allen, also known as Allen City is a ghost town in Pima County in southern Arizona. It was founded fifty miles southeast of Ajo, c. 1880. By 1886, the post office closed and the town has been abandoned since.
  Fact 0.0: Allen, also known as Allen City, is a ghost town in Pima County in southern Arizona.
  Fact 0.1: Allen was founded fifty miles southeast of Ajo, c. 1880.
  Fact 0.2: By 1886, Allen's post office had closed.
  Fact 0.3: Allen has been abandoned since.
Sentence 1: Tracks include Tucson Raceway Park and Rillito Downs. Tucson Raceway Park hosts NASCAR-sanctioned auto racing events and is one of only two asphalt short tracks in Arizona. Rillito Downs is an in-town destination on weekends in January and February each year. This historic track held the first organized quarter horse races in the world, and they are still racing there. The racetrack is threatened by development. The Moltacqua racetrack, was another historic horse racetrack located on what is now Sabino Canyon Road and Vactor Ranch Trail, but it no longer exists.
  Fact 1.0: Tucson Raceway Park and Rillito Downs are tracks.
  Fact 1.1: Tucson Raceway Park hosts NASCAR-sanctioned auto racing events.
  Fact 1.2: Tucson Raceway Park is one of only two asphalt short tracks in Arizona.
  Fact 1.3: Rillito Downs is an in-town destination on weekends in January and February each year.
  Fact 1.4: Rillito Downs held the first organized quarter horse races in the world.
  Fact 1.5: Quarter horses are still racing at Rillito Downs.
  Fact 1.6: The Rillito Downs racetrack is threatened by development.
  Fact 1.7: The Moltacqua racetrack was another historic horse racetrack.
  Fact 1.8: The Moltacqua racetrack was located on what is now Sabino Canyon Road and Vactor Ranch Trail.
  Fact 1.9: The Moltacqua racetrack no longer exists.
Sentence 2: Pima County Natural Resources, Parks and Recreation is the agency within Pima County, Arizona that manages the natural resources, parks, and recreation offerings within Pima County including Tucson, AZ.
  Fact 2.0: Pima County Natural Resources, Parks and Recreation is the agency within Pima County, Arizona that manages the natural resources, parks, and recreation offerings within Pima County.
  Fact 2.1: Pima County includes Tucson, AZ.

Retrieved items:
<item 1>
List of NASCAR Manufacturers' champions
In the 60 seasons the Championship has been awarded, only nine different manufacturers have won it. Chevrolet has been the most successful, with 39 titles. The
second most successful is Ford, with 15 titles.
</item 1>

<item 2>
Area code 404
Area code 404 of the North American Numbering Plan (NANP) identifies a numbering plan area (NPA) that covers Atlanta, Georgia and its closest suburbs, roughly
the area encircled by Interstate 285. It is an enclave area code, completely surrounded by area code 770, which serves most of Atlanta's suburbs. Both 404 and
770 are overlaid by area codes 678 and 470.
</item 2>

<item 3>
Barney Hall
Barney Hall (June 24, 1932January 26, 2016) was an American sports commentator for Motor Racing Network, formerly calling NASCAR races. Hall broadcast races for
over 50 years. Hall is considered as one of the best NASCAR commentators of all-time. MRN director David Hyatt stated, "Motor Racing Network is ‘The Voice of
NASCAR’ and Barney Hall is the voice of MRN."
</item 3>

<item 4>
Paul Allen
Allen and his sister Jody Allen together were the owners and executive producers of Vulcan Productions, a television and film production company headquartered
in Seattle within the entertainment division of Vulcan Inc. Their films have received various recognition, ranging from a Peabody to Independent Spirit Awards,
Grammys and Emmys. In 2014 alone, Allen's film, "We The Economy," won 12 awards including a Webby award for best Online News & Politics Series. The films have
also been nominated for Golden Globes and Academy Awards among many others. Vulcan Productions' films and documentary projects include "Far from Heaven" (2002),
"Hard Candy" (2005), "Rx for Survival: A Global Health Challenge" (2005), "Where God Left His Shoes" (2006), "" (2007), "This Emotional Life" (2010), "We The
Economy" (2014) "Racing Extinction" (2015) and Oscar-nominated "Body Team 12" (2015).
</item 4>

<item 5>
Allen, Arizona
Allen, also known as Allen City is a ghost town in Pima County in southern Arizona. It was founded fifty miles southeast of Ajo, c. 1880. By 1886, the post
office closed and the town has been abandoned since.
</item 5>

<item 6>
Exhibition game
Various auto racing organizations hold exhibition events; these events usually award no championship points to participants, but they do offer prize money to
participants. The NASCAR Sprint Cup Series holds two exhibition events annually - the Sprint Unlimited, held at Daytona International Speedway at the start of
the season, and the NASCAR Sprint All-Star Race, held at Charlotte Motor Speedway midway through the season. Both events carry a hefty purse of over USD
$1,000,000. NASCAR has also held exhibition races at Suzuka Circuit and Twin Ring Motegi in Japan and Calder Park Thunderdome in Australia.
</item 6>

<item 7>
Tucson, Arizona
Tracks include Tucson Raceway Park and Rillito Downs. Tucson Raceway Park hosts NASCAR-sanctioned auto racing events and is one of only two asphalt short tracks
in Arizona. Rillito Downs is an in-town destination on weekends in January and February each year. This historic track held the first organized quarter horse
races in the world, and they are still racing there. The racetrack is threatened by development. The Moltacqua racetrack, was another historic horse racetrack
located on what is now Sabino Canyon Road and Vactor Ranch Trail, but it no longer exists.
</item 7>

<item 8>
Jeff Altenburg
Jeff Altenburg is a professional race car driver born in the USA. He has won sixteen national championships in both amateur and professional racing.
</item 8>

<item 9>
Richmond, Virginia
Auto racing is also popular in the area. The Richmond International Raceway (RIR) has hosted NASCAR Sprint Cup races since 1953, as well as the Capital City 400
from 1962 − 1980. RIR also hosted IndyCar's Suntrust Indy Challenge from 2001 − 2009. Another track, Southside Speedway, has operated since 1959 and sits just
southwest of Richmond in Chesterfield County. This .333-mile (0.536 km) oval short-track has become known as the "Toughest Track in the South" and "The Action
Track", and features weekly stock car racing on Friday nights. Southside Speedway has acted as the breeding grounds for many past NASCAR legends including
Richard Petty, Bobby Allison and Darrell Waltrip, and claims to be the home track of NASCAR superstar Denny Hamlin.
</item 9>

<item 10>
Desert Diamond West Valley Phoenix Grand Prix
After a hiatus of eleven years, the race was revived by the Verizon IndyCar Series in 2016. It was held on Saturday night under the lights. Long considered a
popular Indy car track, Phoenix has a rich history of open wheel races, including a spectacular crash involving Johnny Rutherford (1980), and the final career
victory for Indy legend Mario Andretti (1993).
</item 10>
=== END ITEM id=6645fd317ab49f23 ===
