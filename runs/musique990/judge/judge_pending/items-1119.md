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

This file has 4 items.

=== ITEM id=e1dbd3cb91a011e9 ===
Gold sentences and facts:
Sentence 0: On 27 June 1950, two days after the KPA invaded and three months before the Chinese entered the war, President Truman dispatched the United States Seventh Fleet to the Taiwan Strait, to prevent hostilities between the Nationalist Republic of China (Taiwan) and the People's Republic of China (PRC). On 4 August 1950, with the PRC invasion of Taiwan aborted, Mao Zedong reported to the Politburo that he would intervene in Korea when the People's Liberation Army's (PLA) Taiwan invasion force was reorganized into the PLA North East Frontier Force. China justified its entry into the war as a response to "American aggression in the guise of the UN".
  Fact 0.0: On 27 June 1950, two days after the KPA invaded, President Truman dispatched the United States Seventh Fleet to the Taiwan Strait.
  Fact 0.1: Truman dispatched the Seventh Fleet to prevent hostilities between the Nationalist Republic of China (Taiwan) and the People's Republic of China (PRC).
  Fact 0.2: The Chinese entered the war three months after 27 June 1950.
  Fact 0.3: On 4 August 1950, with the PRC invasion of Taiwan aborted, Mao Zedong reported to the Politburo that he would intervene in Korea.
  Fact 0.4: Mao would intervene in Korea when the People's Liberation Army's Taiwan invasion force was reorganized into the PLA North East Frontier Force.
  Fact 0.5: China justified its entry into the war as a response to American aggression in the guise of the UN.
Sentence 1: Trotsky, and others, believed that the revolution could only succeed in Russia as part of a world revolution. Lenin wrote extensively on the matter and famously declared that Imperialism was the highest stage of capitalism. However, after Lenin's death, Joseph Stalin established 'socialism in one country' for the Soviet Union, creating the model for subsequent inward looking Stalinist states and purging the early Internationalist elements. The internationalist tendencies of the early revolution would be abandoned until they returned in the framework of a client state in competition with the Americans during the Cold War. With the beginning of the new era, the after Stalin period called the "thaw", in the late 1950s, the new political leader Nikita Khrushchev put even more pressure on the Soviet-American relations starting a new wave of anti-imperialist propaganda. In his speech on the UN conference in 1960, he announced the continuation of the war on imperialism, stating that soon the people of different countries will come together and overthrow their imperialist leaders. Although the Soviet Union declared itself anti-imperialist, critics argue that it exhibited tendencies common to historic empires. Some scholars hold that the Soviet Union was a hybrid entity containing elements common to both multinational empires and nation states. It has also been argued that the USSR practiced colonialism as did other imperial powers and was carrying on the old Russian tradition of expansion and control. Mao Zedong once argued that the Soviet Union had itself become an imperialist power while maintaining a socialist façade. Moreover, the ideas of imperialism were widely spread in action on the higher levels of government. Non Russian Marxists within the Russian Federation and later the USSR, like Sultan Galiev and Vasyl Shakhrai, considered the Soviet Regime a renewed version of the Russian imperialism and colonialism.
  Fact 1.0: Trotsky and others believed that the revolution could only succeed in Russia as part of a world revolution.
  Fact 1.1: Lenin wrote extensively on the matter.
  Fact 1.2: Lenin famously declared that Imperialism was the highest stage of capitalism.
  Fact 1.3: After Lenin's death, Joseph Stalin established socialism in one country for the Soviet Union.
  Fact 1.4: Stalin's socialism in one country created the model for subsequent inward-looking Stalinist states.
  Fact 1.5: Stalin's socialism in one country purged the early Internationalist elements.
  Fact 1.6: The internationalist tendencies of the early revolution would be abandoned until they returned in the framework of a client state in competition with the Americans during the Cold War.
  Fact 1.7: In the after-Stalin period called the thaw, in the late 1950s, Nikita Khrushchev became the new political leader.
  Fact 1.8: Khrushchev put even more pressure on Soviet-American relations, starting a new wave of anti-imperialist propaganda.
  Fact 1.9: In his speech on the UN conference in 1960, Khrushchev announced the continuation of the war on imperialism.
  Fact 1.10: Khrushchev stated that soon the people of different countries will come together and overthrow their imperialist leaders.
  Fact 1.11: Although the Soviet Union declared itself anti-imperialist, critics argue that it exhibited tendencies common to historic empires.
  Fact 1.12: Some scholars hold that the Soviet Union was a hybrid entity containing elements common to both multinational empires and nation states.
  Fact 1.13: It has been argued that the USSR practiced colonialism as did other imperial powers.
  Fact 1.14: It has been argued that the USSR was carrying on the old Russian tradition of expansion and control.
  Fact 1.15: Mao Zedong once argued that the Soviet Union had itself become an imperialist power while maintaining a socialist facade.
  Fact 1.16: The ideas of imperialism were widely spread in action on the higher levels of government.
  Fact 1.17: Non-Russian Marxists within the Russian Federation and later the USSR, like Sultan Galiev and Vasyl Shakhrai, considered the Soviet Regime a renewed version of Russian imperialism and colonialism.
Sentence 2: Vladimir Abramovich Rapoport (; 6 November 1907, Vitebsk – 17 June 1975, Moscow) was a Soviet cinematographer. Vladimir Rapoport received the Stalin Prize four times: in 1942, 1946, 1949, 1951 and the USSR State Prize in 1971.
  Fact 2.0: Vladimir Abramovich Rapoport was born on 6 November 1907 in Vitebsk.
  Fact 2.1: Vladimir Abramovich Rapoport died on 17 June 1975 in Moscow.
  Fact 2.2: Vladimir Abramovich Rapoport was a Soviet cinematographer.
  Fact 2.3: Vladimir Rapoport received the Stalin Prize four times.
  Fact 2.4: Vladimir Rapoport received the Stalin Prize in 1942, 1946, 1949 and 1951.
  Fact 2.5: Vladimir Rapoport received the USSR State Prize in 1971.

Retrieved items:
<item 1>
Korean War
On 27 June 1950, two days after the KPA invaded and three months before the Chinese entered the war, President Truman dispatched the United States Seventh Fleet
to the Taiwan Strait, to prevent hostilities between the Nationalist Republic of China (Taiwan) and the People's Republic of China (PRC). On 4 August 1950, with
the PRC invasion of Taiwan aborted, Mao Zedong reported to the Politburo that he would intervene in Korea when the People's Liberation Army's (PLA) Taiwan
invasion force was reorganized into the PLA North East Frontier Force. China justified its entry into the war as a response to "American aggression in the guise
of the UN".
</item 1>

<item 2>
Communism in Korea
Alexandra Kim, a Korean who lived in Russia, is sometimes credited as the first Korean communist. She had joined the Bolsheviks in 1916. In 1917, Vladimir Lenin
sent her to Siberia to mobilize Koreans there against the counter-revolutionary forces and the Allied Expeditionary Forces. In Khabarovsk Kim was in charge of
external affairs at the Far - Eastern Department of the Party. There she met with Yi Dong - Wi, Kim Rip and other Korean independence fighters. Together they
founded the Korean People's Socialist Party, the first Korean communist party on June 28, 1918.
</item 2>

<item 3>
Korean War
A major consideration was the possible Soviet reaction in the event that the US intervened. The Truman administration was fretful that a war in Korea was a
diversionary assault that would escalate to a general war in Europe once the United States committed in Korea. At the same time, "[t]here was no suggestion from
anyone that the United Nations or the United States could back away from [the conflict]". Yugoslavia–a possible Soviet target because of the Tito-Stalin
Split—was vital to the defense of Italy and Greece, and the country was first on the list of the National Security Council's post-North Korea invasion list of
"chief danger spots". Truman believed if aggression went unchecked a chain reaction would be initiated that would marginalize the United Nations and encourage
Communist aggression elsewhere. The UN Security Council approved the use of force to help the South Koreans and the US immediately began using what air and
naval forces that were in the area to that end. The Administration still refrained from committing on the ground because some advisers believed the North
Koreans could be stopped by air and naval power alone.
</item 3>

<item 4>
Imperialism
Trotsky, and others, believed that the revolution could only succeed in Russia as part of a world revolution. Lenin wrote extensively on the matter and famously
declared that Imperialism was the highest stage of capitalism. However, after Lenin's death, Joseph Stalin established 'socialism in one country' for the Soviet
Union, creating the model for subsequent inward looking Stalinist states and purging the early Internationalist elements. The internationalist tendencies of the
early revolution would be abandoned until they returned in the framework of a client state in competition with the Americans during the Cold War. With the
beginning of the new era, the after Stalin period called the "thaw", in the late 1950s, the new political leader Nikita Khrushchev put even more pressure on the
Soviet-American relations starting a new wave of anti-imperialist propaganda. In his speech on the UN conference in 1960, he announced the continuation of the
war on imperialism, stating that soon the people of different countries will come together and overthrow their imperialist leaders. Although the Soviet Union
declared itself anti-imperialist, critics argue that it exhibited tendencies common to historic empires.
</item 4>

<item 5>
Korean War
On 25 June 1950, the United Nations Security Council unanimously condemned the North Korean invasion of the Republic of Korea, with UN Security Council
Resolution 82. The Soviet Union, a veto-wielding power, had boycotted the Council meetings since January 1950, protesting that the Republic of China (Taiwan),
not the People's Republic of China, held a permanent seat in the UN Security Council. After debating the matter, the Security Council, on 27 June 1950,
published Resolution 83 recommending member states provide military assistance to the Republic of Korea. On 27 June President Truman ordered U.S. air and sea
forces to help the South Korean regime. On 4 July the Soviet Deputy Foreign Minister accused the United States of starting armed intervention on behalf of South
Korea.
</item 5>

<item 6>
Vladimir Rapoport
Vladimir Abramovich Rapoport (; 6 November 1907, Vitebsk – 17 June 1975, Moscow) was a Soviet cinematographer. Vladimir Rapoport received the Stalin Prize four
times: in 1942, 1946, 1949, 1951 and the USSR State Prize in 1971.
</item 6>

<item 7>
Molotov–Ribbentrop Pact
When anti-German demonstrations erupted in Prague, Czechoslovakia, the Comintern ordered the Czech Communist Party to employ all of its strength to paralyze
"chauvinist elements." Moscow soon forced the Communist Parties of France and Great Britain to adopt an anti-war position. On 7 September, Stalin called Georgi
Dimitrov,[clarification needed] and the latter sketched a new Comintern line on the war. The new line—which stated that the war was unjust and imperialist—was
approved by the secretariat of the Communist International on 9 September. Thus, the various western Communist parties now had to oppose the war, and to vote
against war credits. Although the French Communists had unanimously voted in Parliament for war credits on 2 September and on 19 September declared their
"unshakeable will" to defend the country, on 27 September the Comintern formally instructed the party to condemn the war as imperialist. By 1 October the French
Communists advocated listening to German peace proposals, and Communist leader Maurice Thorez deserted from the French Army on 4 October and fled to Russia.
Other Communists also deserted from the army.
</item 7>

<item 8>
Korean War
Korea was ruled by Imperial Japan from 1910 until the closing days of World War II. In August 1945, the Soviet Union declared war on Imperial Japan, as a result
of an agreement with the United States, and liberated Korea north of the 38th parallel. U.S. forces subsequently moved into the south. By 1948, as a product of
the Cold War between the Soviet Union and the United States, Korea was split into two regions, with separate governments. Both claimed to be the legitimate
government of all of Korea, and neither accepted the border as permanent. The conflict escalated into open warfare when North Korean forces -- supported by the
Soviet Union and China -- moved into the south on 25 June 1950. On 27 June, the United Nations Security Council authorized the formation and dispatch of UN
forces to Korea to repel what was recognized as a North Korean invasion. Twenty - one countries of the United Nations eventually contributed to the UN force,
with the United States providing 88% of the UN's military personnel.
</item 8>

<item 9>
Korean War
The Chinese intervention in late October 1950 bolstered the Korean People's Air Force (KPAF) of North Korea with the MiG-15, one of the world's most advanced
jet fighters. The fast, heavily armed MiG outflew first-generation UN jets such as the F-80 (United States Air Force) and Gloster Meteors (Royal Australian Air
Force), posing a real threat to B-29 Superfortress bombers even under fighter escort. Fearful of confronting the United States directly, the Soviet Union denied
involvement of their personnel in anything other than an advisory role, but air combat quickly resulted in Soviet pilots dropping their code signals and
speaking over the wireless in Russian. This known direct Soviet participation was a casus belli that the UN Command deliberately overlooked, lest the war for
the Korean peninsula expand to include the Soviet Union, and potentially escalate into atomic warfare.
</item 9>

<item 10>
Korean War
In April 1950, Stalin gave Kim permission to invade the South under the condition that Mao would agree to send reinforcements if they became needed. Stalin made
it clear that Soviet forces would not openly engage in combat, to avoid a direct war with the Americans. Kim met with Mao in May 1950. Mao was concerned that
the Americans would intervene but agreed to support the North Korean invasion. China desperately needed the economic and military aid promised by the Soviets.
At that time, the Chinese were in the process of demobilizing half of the PLA's 5.6 million soldiers. However, Mao sent more ethnic Korean PLA veterans to Korea
and promised to move an army closer to the Korean border. Once Mao's commitment was secured, preparations for war accelerated.
</item 10>
=== END ITEM id=e1dbd3cb91a011e9 ===

=== ITEM id=672831788d7d228c ===
Gold sentences and facts:
Sentence 0: In 1968, Tito offered Czechoslovak leader Alexander Dubček to fly to Prague on three hours notice if Dubček needed help in facing down the Soviets. In April 1969, Tito removed generals Ivan Gošnjak and Rade Hamović in the aftermath of the invasion of Czechoslovakia due to the unpreparedness of the Yugoslav army to respond to a similar invasion of Yugoslavia.
  Fact 0.0: In 1968, Tito offered to fly to Prague on three hours notice to Czechoslovak leader Alexander Dubček.
  Fact 0.1: Tito's offer to Dubček applied if Dubček needed help in facing down the Soviets.
  Fact 0.2: In April 1969, Tito removed generals Ivan Gošnjak and Rade Hamović.
  Fact 0.3: Tito removed generals Ivan Gošnjak and Rade Hamović in the aftermath of the invasion of Czechoslovakia.
  Fact 0.4: Tito removed the generals due to the unpreparedness of the Yugoslav army to respond to a similar invasion of Yugoslavia.
Sentence 1: Because of its neutrality, Yugoslavia would often be rare among Communist countries to have diplomatic relations with right-wing, anti-Communist governments. For example, Yugoslavia was the only communist country allowed to have an embassy in Alfredo Stroessner's Paraguay. One notable exception to Yugoslavia's neutral stance toward anti-communist countries was Chile under Pinochet; Yugoslavia was one of many countries which severed diplomatic relations with Chile after Salvador Allende was overthrown. Yugoslavia also provided military aid and arms supplies to staunchly anti-Communist regimes such as that of Guatemala under Kjell Eugenio Laugerud García.
  Fact 1.0: Because of its neutrality, Yugoslavia would often be rare among Communist countries in having diplomatic relations with right-wing, anti-Communist governments.
  Fact 1.1: Yugoslavia was the only communist country allowed to have an embassy in Alfredo Stroessner's Paraguay.
  Fact 1.2: Chile under Pinochet was one notable exception to Yugoslavia's neutral stance toward anti-communist countries.
  Fact 1.3: Yugoslavia was one of many countries which severed diplomatic relations with Chile after Salvador Allende was overthrown.
  Fact 1.4: Yugoslavia provided military aid and arms supplies to staunchly anti-Communist regimes.
  Fact 1.5: Guatemala under Kjell Eugenio Laugerud García was one such staunchly anti-Communist regime that received Yugoslav military aid and arms.
Sentence 2: Currently, the army is divided into the Regular Army, the Army Reserve, and the Army National Guard. The army is also divided into major branches such as Air Defense Artillery, Infantry, Aviation, Signal Corps, Corps of Engineers, and Armor. Before 1903 members of the National Guard were considered state soldiers unless federalized (i.e., activated) by the President. Since the Militia Act of 1903 all National Guard soldiers have held dual status: as National Guardsmen under the authority of the governor of their state or territory and, when activated, as a reserve of the U.S. Army under the authority of the President.
  Fact 2.0: The army is currently divided into the Regular Army, the Army Reserve, and the Army National Guard.
  Fact 2.1: The army is divided into major branches such as Air Defense Artillery, Infantry, Aviation, Signal Corps, Corps of Engineers, and Armor.
  Fact 2.2: Before 1903, members of the National Guard were considered state soldiers unless federalized (activated) by the President.
  Fact 2.3: Since the Militia Act of 1903, all National Guard soldiers have held dual status.
  Fact 2.4: Under dual status, National Guardsmen are under the authority of the governor of their state or territory.
  Fact 2.5: Under dual status, when activated, National Guardsmen are a reserve of the U.S. Army under the authority of the President.
Sentence 3: The ZH-29 was a semi-automatic rifle developed in Czechoslovakia during the late 1920s, and used by the Chinese National Revolutionary Army. The ZH-29 is one of the first successful self-loading rifles in service.
  Fact 3.0: The ZH-29 was a semi-automatic rifle developed in Czechoslovakia during the late 1920s.
  Fact 3.1: The ZH-29 was used by the Chinese National Revolutionary Army.
  Fact 3.2: The ZH-29 is one of the first successful self-loading rifles in service.

Retrieved items:
<item 1>
Anti-aircraft warfare
The allies' most advanced technologies were showcased by the anti-aircraft defence against the German V-1 cruise missiles (V stands for Vergeltungswaffe,
"retaliation weapon"). The 419th and 601st Antiaircraft Gun Battalions of the US Army were first allocated to the Folkestone-Dover coast to defend London, and
then moved to Belgium to become part of the "Antwerp X" project. With the liberation of Antwerp, the port city immediately became the highest priority target,
and received the largest number of V-1 and V-2 missiles of any city. The smallest tactical unit of the operation was a gun battery consisting of four 90 mm guns
firing shells equipped with a radio proximity fuse. Incoming targets were acquired and automatically tracked by SCR-584 radar, developed at the MIT Rad Lab.
Output from the gun-laying radar was fed to the M-9 director, an electronic analog computer developed at Bell Laboratories to calculate the lead and elevation
corrections for the guns. With the help of these three technologies, close to 90% of the V-1 missiles, on track to the defence zone around the port, were
destroyed.
</item 1>

<item 2>
Modern history
The Soviet Union created the Eastern Bloc of countries that it occupied, annexing some as Soviet Socialist Republics and maintaining others as satellite states
that would later form the Warsaw Pact. The United States and various western European countries began a policy of "containment" of communism and forged myriad
alliances to this end, including NATO. Several of these western countries also coordinated efforts regarding the rebuilding of western Europe, including western
Germany, which the Soviets opposed. In other regions of the world, such as Latin America and Southeast Asia, the Soviet Union fostered communist revolutionary
movements, which the United States and many of its allies opposed and, in some cases, attempted to "roll back". Many countries were prompted to align themselves
with the nations that would later form either NATO or the Warsaw Pact, though other movements would also emerge.
</item 2>

<item 3>
Korean War
The Chinese intervention in late October 1950 bolstered the Korean People's Air Force (KPAF) of North Korea with the MiG-15, one of the world's most advanced
jet fighters. The fast, heavily armed MiG outflew first-generation UN jets such as the F-80 (United States Air Force) and Gloster Meteors (Royal Australian Air
Force), posing a real threat to B-29 Superfortress bombers even under fighter escort. Fearful of confronting the United States directly, the Soviet Union denied
involvement of their personnel in anything other than an advisory role, but air combat quickly resulted in Soviet pilots dropping their code signals and
speaking over the wireless in Russian. This known direct Soviet participation was a casus belli that the UN Command deliberately overlooked, lest the war for
the Korean peninsula expand to include the Soviet Union, and potentially escalate into atomic warfare.
</item 3>

<item 4>
Anti-aircraft warfare
From the early 1930s eight countries developed radar, these developments were sufficiently advanced by the late 1930s for development work on sound locating
acoustic devices to be generally halted, although equipment was retained. Furthermore, in Britain the volunteer Observer Corps formed in 1925 provided a network
of observation posts to report hostile aircraft flying over Britain. Initially radar was used for airspace surveillance to detect approaching hostile aircraft.
However, the German Würzburg radar was capable of providing data suitable for controlling AA guns and the British AA No 1 Mk 1 GL radar was designed to be used
on AA gun positions.
</item 4>

<item 5>
ZH-29
The ZH-29 was a semi-automatic rifle developed in Czechoslovakia during the late 1920s, and used by the Chinese National Revolutionary Army. The ZH-29 is one of
the first successful self-loading rifles in service.
</item 5>

<item 6>
Molotov–Ribbentrop Pact
When anti-German demonstrations erupted in Prague, Czechoslovakia, the Comintern ordered the Czech Communist Party to employ all of its strength to paralyze
"chauvinist elements." Moscow soon forced the Communist Parties of France and Great Britain to adopt an anti-war position. On 7 September, Stalin called Georgi
Dimitrov,[clarification needed] and the latter sketched a new Comintern line on the war. The new line—which stated that the war was unjust and imperialist—was
approved by the secretariat of the Communist International on 9 September. Thus, the various western Communist parties now had to oppose the war, and to vote
against war credits. Although the French Communists had unanimously voted in Parliament for war credits on 2 September and on 19 September declared their
"unshakeable will" to defend the country, on 27 September the Comintern formally instructed the party to condemn the war as imperialist. By 1 October the French
Communists advocated listening to German peace proposals, and Communist leader Maurice Thorez deserted from the French Army on 4 October and fled to Russia.
Other Communists also deserted from the army.
</item 6>

<item 7>
Warsaw Pact
The multi-national Communist armed forces' sole joint action was the Warsaw Pact invasion of Czechoslovakia in August 1968. All member countries, with the
exception of the Socialist Republic of Romania and the People's Republic of Albania participated in the invasion.
</item 7>

<item 8>
Josip Broz Tito
Because of its neutrality, Yugoslavia would often be rare among Communist countries to have diplomatic relations with right-wing, anti-Communist governments.
For example, Yugoslavia was the only communist country allowed to have an embassy in Alfredo Stroessner's Paraguay. One notable exception to Yugoslavia's
neutral stance toward anti-communist countries was Chile under Pinochet; Yugoslavia was one of many countries which severed diplomatic relations with Chile
after Salvador Allende was overthrown. Yugoslavia also provided military aid and arms supplies to staunchly anti-Communist regimes such as that of Guatemala
under Kjell Eugenio Laugerud García.
</item 8>

<item 9>
27th (Home Counties) Anti-Aircraft Brigade
27th (Home Counties) Anti-Aircraft Brigade (27 AA Bde) was an Air Defence formation of the British Army in World War II that served in The Blitz and later
converted to infantry.
</item 9>

<item 10>
Anti-aircraft warfare
Initially sensors were optical and acoustic devices developed during the First World War and continued into the 1930s, but were quickly superseded by radar,
which in turn was supplemented by optronics in the 1980s. Command and control remained primitive until the late 1930s, when Britain created an integrated system
for ADGB that linked the ground-based air defence of the army's AA Command, although field-deployed air defence relied on less sophisticated arrangements. NATO
later called these arrangements an "air defence ground environment", defined as "the network of ground radar sites and command and control centres within a
specific theatre of operations which are used for the tactical control of air defence operations".
</item 10>
=== END ITEM id=672831788d7d228c ===

=== ITEM id=ebb8ecf75608ac2a ===
Gold sentences and facts:
Sentence 0: "Never Gonna Fall in Love Again" is a song co-written and recorded by American pop rock artist Eric Carmen. It was released as the second single from Carmen's self-titled debut solo album, the song peaked at number 11 on the US "Billboard" Hot 100 chart in June 1976, remaining in the Top 40 for ten weeks. The song reached number one on the "Billboard" Easy Listening chart. In Canada, it was a number-one hit on both charts.
  Fact 0.0: "Never Gonna Fall in Love Again" is a song co-written and recorded by American pop rock artist Eric Carmen.
  Fact 0.1: "Never Gonna Fall in Love Again" was released as the second single from Carmen's self-titled debut solo album.
  Fact 0.2: "Never Gonna Fall in Love Again" peaked at number 11 on the US Billboard Hot 100 chart in June 1976.
  Fact 0.3: "Never Gonna Fall in Love Again" remained in the Top 40 for ten weeks.
  Fact 0.4: "Never Gonna Fall in Love Again" reached number one on the Billboard Easy Listening chart.
  Fact 0.5: In Canada, "Never Gonna Fall in Love Again" was a number-one hit on both charts.
Sentence 1: Gold Hill is a small unincorporated community in southeastern Rowan County, North Carolina near the Cabarrus County line. It is situated near the Yadkin River and is served by U.S. Highway 52 and Old Beatty Ford Road. Gold was found in this small town outside Salisbury in the 19th century.
  Fact 1.0: Gold Hill is a small unincorporated community in southeastern Rowan County, North Carolina.
  Fact 1.1: Gold Hill is near the Cabarrus County line.
  Fact 1.2: Gold Hill is situated near the Yadkin River.
  Fact 1.3: Gold Hill is served by U.S. Highway 52 and Old Beatty Ford Road.
  Fact 1.4: Gold was found in Gold Hill, a small town outside Salisbury, in the 19th century.
Sentence 2: Cleveland is a town in the Cleveland Township of Rowan County, North Carolina, United States. The population was 871 at the 2010 census.
  Fact 2.0: Cleveland is a town in the Cleveland Township of Rowan County, North Carolina, United States.
  Fact 2.1: The population of Cleveland was 871 at the 2010 census.
Sentence 3: The Definitive Collection is a 1997 greatest hits compilation album of all the singles released by Cleveland, Ohio singer-songwriter Eric Carmen. It features five hits by the Raspberries, a power pop group which he led in the early 1970s. It also contains his versions of two major hits which he wrote for Shaun Cassidy, two popular songs from the movie "Dirty Dancing", and his greatest hit, "All By Myself".
  Fact 3.0: The Definitive Collection is a 1997 greatest hits compilation album.
  Fact 3.1: The Definitive Collection compiles all the singles released by Cleveland, Ohio singer-songwriter Eric Carmen.
  Fact 3.2: The Definitive Collection features five hits by the Raspberries.
  Fact 3.3: The Raspberries are a power pop group which Eric Carmen led in the early 1970s.
  Fact 3.4: The Definitive Collection contains Eric Carmen's versions of two major hits which he wrote for Shaun Cassidy.
  Fact 3.5: The Definitive Collection contains two popular songs from the movie "Dirty Dancing".
  Fact 3.6: The Definitive Collection contains Eric Carmen's greatest hit, "All By Myself".

Retrieved items:
<item 1>
Linndale, Ohio
Linndale is the smallest village in Cuyahoga County, Ohio, United States. It is landlocked, surrounded by the cities of Cleveland and Brooklyn. According to the
2010 census, the village achieved the second highest growth rate in Cuyahoga County: 53% as the population increased from 117 to 179, although the last house
was built in 1968 and there are only 37 residential addresses.
</item 1>

<item 2>
Claridon, Marion County, Ohio
Claridon is an unincorporated community in Marion County, Ohio, United States. Claridon is located on Ohio State Route 95, east of Marion, between Marion and
Mt. Gilead. The community is served by River Valley Local School District.
</item 2>

<item 3>
Change of Heart (Eric Carmen album)
Change of Heart is a 1978 album by Eric Carmen. It was his third solo LP, and reached #137 on the "Billboard" album chart.
</item 3>

<item 4>
Beach City, Ohio
Beach City is a village in Stark County, Ohio, United States. The population was 1,033 at the 2010 census. It is part of the Canton-Massillon, OH Metropolitan
Statistical Area.
</item 4>

<item 5>
Never Gonna Fall in Love Again
"Never Gonna Fall in Love Again" is a song co-written and recorded by American pop rock artist Eric Carmen. It was released as the second single from Carmen's
self-titled debut solo album, the song peaked at number 11 on the US "Billboard" Hot 100 chart in June 1976, remaining in the Top 40 for ten weeks. The song
reached number one on the "Billboard" Easy Listening chart. In Canada, it was a number-one hit on both charts.
</item 5>

<item 6>
Falling Waters, West Virginia
Falling Waters is a census-designated place (CDP) on the Potomac River in Berkeley County, West Virginia. It is located along Williamsport Pike (US 11) north of
Martinsburg. According to the 2010 census, Falling Waters has a population of 876. An 1887 "Scientific American" article claimed that the first U.S. railroad
was built in Falling Waters in 1814.
</item 6>

<item 7>
The Definitive Collection (Eric Carmen album)
The Definitive Collection is a 1997 greatest hits compilation album of all the singles released by Cleveland, Ohio singer-songwriter Eric Carmen. It features
five hits by the Raspberries, a power pop group which he led in the early 1970s. It also contains his versions of two major hits which he wrote for Shaun
Cassidy, two popular songs from the movie "Dirty Dancing", and his greatest hit, "All By Myself".
</item 7>

<item 8>
Lorain City School District
The Lorain City School District is a public school district serving the city of Lorain, Ohio, which is located 25 miles west of Cleveland. The district is the
tenth largest urban school district in the State of Ohio.
</item 8>

<item 9>
Take Me Home, Country Roads
vinyl singles Audio sample file help
</item 9>

<item 10>
Hungry Eyes
``Hungry Eyes ''is a song performed by American artist Eric Carmen, a former member of the band Raspberries, and was featured in the film Dirty Dancing (1987).
The song was recorded at Beachwood Studios in Beachwood, Ohio in 1987.`` Hungry Eyes'' peaked at # 4 on the Billboard Hot 100 chart and # 3 on the Cash Box Top
100 in 1988. The power ballad was not released commercially in the UK, but it managed to peak at # 82 in January 1988, having charted purely on import sales.
</item 10>
=== END ITEM id=ebb8ecf75608ac2a ===

=== ITEM id=7466d524e1f35806 ===
Gold sentences and facts:
Sentence 0: Rio Linda High School is a high school located in Rio Linda, Sacramento, CA. It has an enrollment of 2,035 students. It is part of the Twin Rivers Unified School District, and was formerly part of the Grant Unified School District.
  Fact 0.0: Rio Linda High School is a high school.
  Fact 0.1: Rio Linda High School is located in Rio Linda, Sacramento, CA.
  Fact 0.2: Rio Linda High School has an enrollment of 2,035 students.
  Fact 0.3: Rio Linda High School is part of the Twin Rivers Unified School District.
  Fact 0.4: Rio Linda High School was formerly part of the Grant Unified School District.
Sentence 1: Rank State / Region Number of billionaires California 124 New York 93 Florida 44 5 Illinois 17 Texas 48 5 Connecticut 17 7 Washington 13 11 Pennsylvania 10 15 Wisconsin 9 13 Arizona 9 25 Virginia 5 23 Minnesota 5 9 Colorado 10 10 Massachusetts 10 29 North Carolina 16 Wyoming 9 33 Hawaii 51 Washington, D.C. 8 Michigan 11 12 Tennessee 10 19 New Jersey 8 14 Georgia (U.S. state) 9 24 Oklahoma 5 45 Alaska 0 38 New Hampshire 21 Ohio 6 32 Oregon 22 Arkansas 5 17 Maryland 8 42 Utah 26 Indiana 31 Nebraska 50 Vermont 0 27 Montana 30 Kansas 39 Rhode Island 34 Iowa 40 South Carolina 35 Kentucky 20 Missouri 6 36 Louisiana 43 West Virginia 49 North Dakota 0 28 Idaho 18 Nevada 8 37 Maine 41 South Dakota 47 Mississippi 0 48 New Mexico 0 44 Alabama 0 46 Delaware 0 -- Total United States 525
  Fact 1.0: The table lists the number of billionaires by state or region, with the total for the United States being 525.
  Fact 1.1: California had 124 billionaires.
  Fact 1.2: New York had 93 billionaires.
  Fact 1.3: Florida had 44 billionaires.
  Fact 1.4: The table lists 5 in Florida's row.
  Fact 1.5: Illinois had 17 billionaires.
  Fact 1.6: Texas had 48 billionaires.
  Fact 1.7: The table lists 5 in Texas's row.
  Fact 1.8: Connecticut had 17 billionaires.
  Fact 1.9: The table lists 7 in Connecticut's row.
  Fact 1.10: Washington had 13 billionaires.
  Fact 1.11: The table lists 11 in Washington's row.
  Fact 1.12: Pennsylvania had 10 billionaires.
  Fact 1.13: The table lists 15 in Pennsylvania's row.
  Fact 1.14: Wisconsin had 9 billionaires.
  Fact 1.15: The table lists 13 in Wisconsin's row.
  Fact 1.16: Arizona had 9 billionaires.
  Fact 1.17: The table lists 25 in Arizona's row.
  Fact 1.18: Virginia had 5 billionaires.
  Fact 1.19: The table lists 23 in Virginia's row.
  Fact 1.20: Minnesota had 5 billionaires.
  Fact 1.21: The table lists 9 in Minnesota's row.
  Fact 1.22: Colorado had 10 billionaires.
  Fact 1.23: The table lists 10 in Colorado's row.
  Fact 1.24: Massachusetts had 10 billionaires.
  Fact 1.25: The table lists 29 in Massachusetts's row.
  Fact 1.26: North Carolina had 16 billionaires.
  Fact 1.27: Wyoming had 9 billionaires.
  Fact 1.28: The table lists 33 in Wyoming's row.
  Fact 1.29: Hawaii had 5 billionaires.
  Fact 1.30: The table lists 51 in Hawaii's row.
  Fact 1.31: Washington, D.C. had 8 billionaires.
  Fact 1.32: Michigan had 11 billionaires.
  Fact 1.33: The table lists 12 in Michigan's row.
  Fact 1.34: Tennessee had 10 billionaires.
  Fact 1.35: The table lists 19 in Tennessee's row.
  Fact 1.36: New Jersey had 8 billionaires.
  Fact 1.37: The table lists 14 in New Jersey's row.
  Fact 1.38: Georgia had 9 billionaires.
  Fact 1.39: The table lists 24 in Georgia's row.
  Fact 1.40: Oklahoma had 5 billionaires.
  Fact 1.41: The table lists 45 in Oklahoma's row.
  Fact 1.42: Alaska had 0 billionaires.
  Fact 1.43: The table lists 38 in Alaska's row.
  Fact 1.44: New Hampshire had 21 billionaires.
  Fact 1.45: Ohio had 6 billionaires.
  Fact 1.46: The table lists 32 in Ohio's row.
  Fact 1.47: Oregon had 22 billionaires.
  Fact 1.48: Arkansas had 5 billionaires.
  Fact 1.49: The table lists 17 in Arkansas's row.
  Fact 1.50: Maryland had 8 billionaires.
  Fact 1.51: The table lists 42 in Maryland's row.
  Fact 1.52: Utah had 26 billionaires.
  Fact 1.53: Indiana had 31 billionaires.
  Fact 1.54: Nebraska had 50 billionaires.
  Fact 1.55: Vermont had 0 billionaires.
  Fact 1.56: The table lists 27 in Vermont's row.
  Fact 1.57: Montana had 30 billionaires.
  Fact 1.58: Kansas had 39 billionaires.
  Fact 1.59: Rhode Island had 34 billionaires.
  Fact 1.60: Iowa had 40 billionaires.
  Fact 1.61: South Carolina had 35 billionaires.
  Fact 1.62: Kentucky had 20 billionaires.
  Fact 1.63: Missouri had 6 billionaires.
  Fact 1.64: The table lists 36 in Missouri's row.
  Fact 1.65: Louisiana had 43 billionaires.
  Fact 1.66: West Virginia had 49 billionaires.
  Fact 1.67: North Dakota had 0 billionaires.
  Fact 1.68: The table lists 28 in North Dakota's row.
  Fact 1.69: Idaho had 18 billionaires.
  Fact 1.70: Nevada had 8 billionaires.
  Fact 1.71: The table lists 37 in Nevada's row.
  Fact 1.72: Maine had 41 billionaires.
  Fact 1.73: South Dakota had 47 billionaires.
  Fact 1.74: Mississippi had 0 billionaires.
  Fact 1.75: The table lists 48 in Mississippi's row.
  Fact 1.76: New Mexico had 0 billionaires.
  Fact 1.77: The table lists 44 in New Mexico's row.
  Fact 1.78: Alabama had 0 billionaires.
  Fact 1.79: The table lists 46 in Alabama's row.
  Fact 1.80: Delaware had 0 billionaires.
  Fact 1.81: The table total for the United States is 525 billionaires.
Sentence 2: The history of Sacramento, California, began with its founding by Samuel Brannan and John Augustus Sutter, Jr. in 1848 around an embarcadero that his father, John Sutter, Sr. constructed at the confluence of the American and Sacramento Rivers a few years prior.
  Fact 2.0: The history of Sacramento, California began with its founding by Samuel Brannan and John Augustus Sutter, Jr. in 1848.
  Fact 2.1: Sacramento was founded around an embarcadero.
  Fact 2.2: John Sutter, Sr. constructed the embarcadero a few years before 1848.
  Fact 2.3: The embarcadero was at the confluence of the American and Sacramento Rivers.
  Fact 2.4: John Augustus Sutter, Jr. is the son of John Sutter, Sr.
Sentence 3: Rumors of the discovery of gold were confirmed in March 1848 by San Francisco newspaper publisher and merchant Samuel Brannan. Brannan hurriedly set up a store to sell gold prospecting supplies, and walked through the streets of San Francisco, holding aloft a vial of gold, shouting ``Gold! Gold! Gold from the American River! ''
  Fact 3.0: Rumors of the discovery of gold were confirmed in March 1848.
  Fact 3.1: Samuel Brannan, a San Francisco newspaper publisher and merchant, confirmed the rumors of gold.
  Fact 3.2: Brannan hurriedly set up a store to sell gold prospecting supplies.
  Fact 3.3: Brannan walked through the streets of San Francisco holding aloft a vial of gold.
  Fact 3.4: Brannan shouted 'Gold! Gold! Gold from the American River!'

Retrieved items:
<item 1>
Mother lode
In the United States, Mother Lode is most famously the name given to a long alignment of hard - rock gold deposits stretching northwest - southeast in the
Sierra Nevada of California. It was discovered in the early 1850s, during the California gold rush. The California Mother Lode is a zone from 1.5 to 6
kilometres (0.93 to 3.73 mi) wide and 190 kilometres (120 mi) long, between Georgetown on the north and Mormon Bar on the south.
</item 1>

<item 2>
New York City
Many Fortune 500 corporations are headquartered in New York City, as are a large number of foreign corporations. One out of ten private sector jobs in the city
is with a foreign company. New York City has been ranked first among cities across the globe in attracting capital, business, and tourists. This ability to
attract foreign investment helped New York City top the FDi Magazine American Cities of the Future ranking for 2013.
</item 2>

<item 3>
Atlantic City, Wyoming
Atlantic City is a census-designated place (CDP) in Fremont County, Wyoming, United States. The population was 37 at the 2010 census. The community is a small
mining settlement in a gulch near South Pass in southwestern Wyoming. It was founded as a mining camp following the 1867 gold rush in the region. The town
declined following the end of the placer gold rush in the early 1870s, but continued to exist as advances in mining technology allowed further extraction of
gold. From the 1960s until 1983, it was the location of US Steel iron ore mine. The town is accessible by gravel roads from nearby Wyoming Highway 28.
</item 3>

<item 4>
Klondike Gold Rush
The Klondike Gold Rush was a migration by an estimated 100,000 prospectors to the Klondike region of the Yukon in north - western Canada between 1896 and 1899.
Gold was discovered there by local miners on August 16, 1896, and, when news reached Seattle and San Francisco the following year, it triggered a stampede of
prospectors. Some became wealthy, but the majority went in vain. It has been immortalized in photographs, books, films, and artifacts.
</item 4>

<item 5>
California
California (/ ˌkælɪˈfɔːrnjə, - niə / (listen) KAL - i - FORN - yə, - FOR - nee - ə) is a state in the Pacific Region of the United States. With 39.3 million
residents, California is the most populous state in the United States and the third most extensive by area. The state capital is Sacramento. The Greater Los
Angeles Area and the San Francisco Bay Area are the nation's second - and fifth-most populous urban regions, with 18.7 million and 8.8 million residents
respectively. Los Angeles is California's most populous city, and the country's second largest after New York City. California also has the nation's most
populous county, Los Angeles County; its largest county by area, San Bernardino County; and its fifth most densely populated county, San Francisco.
</item 5>

<item 6>
List of U.S. states by the number of billionaires
Rank State / Region Number of billionaires California 124 New York 93 Florida 44 5 Illinois 17 Texas 48 5 Connecticut 17 7 Washington 13 11 Pennsylvania 10 15
Wisconsin 9 13 Arizona 9 25 Virginia 5 23 Minnesota 5 9 Colorado 10 10 Massachusetts 10 29 North Carolina 16 Wyoming 9 33 Hawaii 51 Washington, D.C. 8 Michigan
11 12 Tennessee 10 19 New Jersey 8 14 Georgia (U.S. state) 9 24 Oklahoma 5 45 Alaska 0 38 New Hampshire 21 Ohio 6 32 Oregon 22 Arkansas 5 17 Maryland 8 42 Utah
26 Indiana 31 Nebraska 50 Vermont 0 27 Montana 30 Kansas 39 Rhode Island 34 Iowa 40 South Carolina 35 Kentucky 20 Missouri 6 36 Louisiana 43 West Virginia 49
North Dakota 0 28 Idaho 18 Nevada 8 37 Maine 41 South Dakota 47 Mississippi 0 48 New Mexico 0 44 Alabama 0 46 Delaware 0 -- Total United States 525
</item 6>

<item 7>
Colorado Territory
A group of Cherokee crossed the South Platte and Cache la Poudre River valleys on their way to California in 1848 during the California Gold Rush. They reported
finding trace amounts of gold in the South Platte and its tributaries as they passed along the mountains. In the south, in the San Luis Valley, early Mexican
families established themselves in large land grants (later contested by the U.S.) from the Mexican government.
</item 7>

<item 8>
California Gold Rush
Rumors of the discovery of gold were confirmed in March 1848 by San Francisco newspaper publisher and merchant Samuel Brannan. Brannan hurriedly set up a store
to sell gold prospecting supplies, and walked through the streets of San Francisco, holding aloft a vial of gold, shouting ``Gold! Gold! Gold from the American
River! ''
</item 8>

<item 9>
San Francisco
San Francisco is located on the West Coast of the United States at the north end of the San Francisco Peninsula and includes significant stretches of the
Pacific Ocean and San Francisco Bay within its boundaries. Several picturesque islands—Alcatraz, Treasure Island and the adjacent Yerba Buena Island, and small
portions of Alameda Island, Red Rock Island, and Angel Island—are part of the city. Also included are the uninhabited Farallon Islands, offshore in the Pacific
Ocean. The mainland within the city limits roughly forms a "seven-by-seven-mile square", a common local colloquialism referring to the city's shape, though its
total area, including water, is nearly .
</item 9>

<item 10>
San Francisco Bay Area
The ``East Bay ''is the densest region of the Bay Area outside of San Francisco and includes cities and towns in Alameda and Contra Costa counties, centered
around Oakland. As one of the larger subregions, the East Bay includes a variety of enclaves, including the suburban Tri-Valley area and the highly urban
western part of the subregion that runs alongside the bay. The`` Peninsula'' subregion includes the cities and towns on the San Francisco Peninsula, excluding
the titular city of San Francisco. Its eastern half, which runs alongside the Bay, is highly populated while its less populated western coast traces the
coastline of the Pacific Ocean and is known for its open space and hiking trails. Roughly coinciding with the borders of San Mateo county, it also includes the
northwestern Santa Clara county cities of Palo Alto, Mountain View, and Los Altos. The ``South Bay ''includes all of the rest of the cities in Santa Clara
county, centered around San Jose, the largest city in Northern California. It is roughly synonymous with Silicon Valley due to its high concentration of tech
companies, although the industry also has a significant presence in the rest of the Bay Area.
</item 10>
=== END ITEM id=7466d524e1f35806 ===
