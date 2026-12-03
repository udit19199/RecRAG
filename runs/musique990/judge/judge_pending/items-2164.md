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

This file has 7 items.

=== ITEM id=b3cc01d49f49763b ===
Gold sentences and facts:
Sentence 0: The Definitive Collection is a 1997 greatest hits compilation album of all the singles released by Cleveland, Ohio singer-songwriter Eric Carmen. It features five hits by the Raspberries, a power pop group which he led in the early 1970s. It also contains his versions of two major hits which he wrote for Shaun Cassidy, two popular songs from the movie "Dirty Dancing", and his greatest hit, "All By Myself".
  Fact 0.0: The Definitive Collection is a 1997 greatest hits compilation album of all the singles released by Cleveland, Ohio singer-songwriter Eric Carmen.
  Fact 0.1: The Definitive Collection features five hits by the Raspberries, a power pop group which Eric Carmen led in the early 1970s.
  Fact 0.2: The Definitive Collection contains Eric Carmen's versions of two major hits which he wrote for Shaun Cassidy.
  Fact 0.3: The Definitive Collection contains two popular songs from the movie 'Dirty Dancing'.
  Fact 0.4: The Definitive Collection contains Eric Carmen's greatest hit, 'All By Myself'.
Sentence 1: Tonight You're Mine is a 1980 album by Eric Carmen. There is speculation that its title was inspired by the opening line in the Shirelles song "Will You Still Love Me Tomorrow", though this is not confirmed. It peaked at #160 on the "Billboard" album chart. It contained the singles "It Hurts Too Much" (#75 US "Billboard" Hot 100 and number three in South Africa) and "All For Love".
  Fact 1.0: Tonight You're Mine is a 1980 album by Eric Carmen.
  Fact 1.1: There is speculation that the title of Tonight You're Mine was inspired by the opening line in the Shirelles song 'Will You Still Love Me Tomorrow', though this is not confirmed.
  Fact 1.2: Tonight You're Mine peaked at #160 on the Billboard album chart.
  Fact 1.3: Tonight You're Mine contained the singles 'It Hurts Too Much' and 'All For Love'.
  Fact 1.4: 'It Hurts Too Much' reached #75 on the US Billboard Hot 100 and number three in South Africa.
Sentence 2: Gold Hill is a small unincorporated community in southeastern Rowan County, North Carolina near the Cabarrus County line. It is situated near the Yadkin River and is served by U.S. Highway 52 and Old Beatty Ford Road. Gold was found in this small town outside Salisbury in the 19th century.
  Fact 2.0: Gold Hill is a small unincorporated community in southeastern Rowan County, North Carolina.
  Fact 2.1: Gold Hill is near the Cabarrus County line.
  Fact 2.2: Gold Hill is situated near the Yadkin River.
  Fact 2.3: Gold Hill is served by U.S. Highway 52 and Old Beatty Ford Road.
  Fact 2.4: Gold was found in Gold Hill, a small town outside Salisbury, in the 19th century.
Sentence 3: Cleveland is a town in the Cleveland Township of Rowan County, North Carolina, United States. The population was 871 at the 2010 census.
  Fact 3.0: Cleveland is a town in the Cleveland Township of Rowan County, North Carolina, United States.
  Fact 3.1: The population of Cleveland was 871 at the 2010 census.

Retrieved items:
<item 1>
Because You're Mine
Because You're Mine is a 1952 musical comedy film starring Mario Lanza. Directed by Alexander Hall, the film also stars Doretta Morrow, James Whitmore, and Dean
Miller.
</item 1>

<item 2>
Hungry Eyes
``Hungry Eyes ''is a song performed by American artist Eric Carmen, a former member of the band Raspberries, and was featured in the film Dirty Dancing (1987).
The song was recorded at Beachwood Studios in Beachwood, Ohio in 1987.`` Hungry Eyes'' peaked at # 4 on the Billboard Hot 100 chart and # 3 on the Cash Box Top
100 in 1988. The power ballad was not released commercially in the UK, but it managed to peak at # 82 in January 1988, having charted purely on import sales.
</item 2>

<item 3>
Area code 951
Area code 951 is a California telephone area code that was split from area code 909 on July 17, 2004. It covers western Riverside County, including, Beaumont,
Corona, Canyon Lake, Riverside, Temescal Canyon, Woodcrest, Arlington, Mira Loma, Moreno Valley, Perris, Sun City, Lake Elsinore, Wildomar, Murrieta, Temecula,
San Jacinto, Hemet, Lakeview, Nuevo, Norco, Banning, Eastvale, Quail Valley, and Idyllwild.
</item 3>

<item 4>
You Were Mine
"You Were Mine" is a song recorded by American country music group Dixie Chicks. It was released in December 1998 as the fourth single from the album "Wide Open
Spaces". The song hit number one on the U.S. Country singles chart, spending two weeks there in March 1999. It also placed 34th on the Billboard Hot 100 Pop
singles chart, and reached third place on Canada's country music chart.
</item 4>

<item 5>
Heart Like Mine
"Heart Like Mine" is a song co-written and recorded by American country music artist Miranda Lambert. It was released in January 2011 as the fifth and final
single from her 2009 album "Revolution". Lambert co-wrote this song with Ashley Monroe and Travis Howard.
</item 5>

<item 6>
Change of Heart (Eric Carmen album)
Change of Heart is a 1978 album by Eric Carmen. It was his third solo LP, and reached #137 on the "Billboard" album chart.
</item 6>

<item 7>
The Definitive Collection (Eric Carmen album)
The Definitive Collection is a 1997 greatest hits compilation album of all the singles released by Cleveland, Ohio singer-songwriter Eric Carmen. It features
five hits by the Raspberries, a power pop group which he led in the early 1970s. It also contains his versions of two major hits which he wrote for Shaun
Cassidy, two popular songs from the movie "Dirty Dancing", and his greatest hit, "All By Myself".
</item 7>

<item 8>
Tonight You're Mine
Tonight You're Mine is a 1980 album by Eric Carmen. There is speculation that its title was inspired by the opening line in the Shirelles song "Will You Still
Love Me Tomorrow", though this is not confirmed. It peaked at #160 on the "Billboard" album chart. It contained the singles "It Hurts Too Much" (#75 US
"Billboard" Hot 100 and number three in South Africa) and "All For Love".
</item 8>

<item 9>
You Belong to Me (1952 song)
The first 1952 recording of the song was by Joni James. She had seen the sheet music in the Woods Building in Chicago and the lyrics attracted her. She recorded
the song in February, 1952, in Chicago and it was released in March on the local Sharp Records label as her second single on August 5, 1952, after Jo Stafford,
Patti Page and Dean Martin had covered it. James' version also was issued on M-G-M Records for national distribution. The best - known early 1952 version of the
song was recorded after James' recording by Sue Thompson on Mercury's country label as catalog number 6407. It was soon covered by Patti Page, whose version was
issued by Mercury as catalog number 5899, with ``I Went to Your Wedding ''(a bigger Patti Page hit, reaching No 1) on the flip side. It entered the Billboard
chart on August 22, 1952, and lasted 12 weeks on the chart, peaking at No. 4.
</item 9>

<item 10>
Never Gonna Fall in Love Again
"Never Gonna Fall in Love Again" is a song co-written and recorded by American pop rock artist Eric Carmen. It was released as the second single from Carmen's
self-titled debut solo album, the song peaked at number 11 on the US "Billboard" Hot 100 chart in June 1976, remaining in the Top 40 for ten weeks. The song
reached number one on the "Billboard" Easy Listening chart. In Canada, it was a number-one hit on both charts.
</item 10>
=== END ITEM id=b3cc01d49f49763b ===

=== ITEM id=7e18afa5fa1e1e4e ===
Gold sentences and facts:
Sentence 0: Victor L. Denisov (Victor Leonovich Denisov) (17 January 1944, Moscow, USSR) – a Russian playwright. The author of 33 plays. Known for depicting reality in forms and displays that are not typical to the Russian theater. A member of the Moscow Writers Union (1995) and of the Theater Workers Union of the Russian Federation. A specialist in American 20th century drama. A translator of more than 20 plays from English, as well as of novels, novellas, short stories and essays. Ph.D. in philology (1982).
  Fact 0.0: Victor L. Denisov (Victor Leonovich Denisov) was born on 17 January 1944 in Moscow, USSR.
  Fact 0.1: Victor L. Denisov is a Russian playwright.
  Fact 0.2: Victor L. Denisov is the author of 33 plays.
  Fact 0.3: Victor L. Denisov is known for depicting reality in forms and displays that are not typical to the Russian theater.
  Fact 0.4: Victor L. Denisov has been a member of the Moscow Writers Union since 1995.
  Fact 0.5: Victor L. Denisov is a member of the Theater Workers Union of the Russian Federation.
  Fact 0.6: Victor L. Denisov is a specialist in American 20th century drama.
  Fact 0.7: Victor L. Denisov is a translator of more than 20 plays from English.
  Fact 0.8: Victor L. Denisov is a translator of novels, novellas, short stories and essays from English.
  Fact 0.9: Victor L. Denisov holds a Ph.D. in philology, received in 1982.
Sentence 1: On 27 June 1950, two days after the KPA invaded and three months before the Chinese entered the war, President Truman dispatched the United States Seventh Fleet to the Taiwan Strait, to prevent hostilities between the Nationalist Republic of China (Taiwan) and the People's Republic of China (PRC). On 4 August 1950, with the PRC invasion of Taiwan aborted, Mao Zedong reported to the Politburo that he would intervene in Korea when the People's Liberation Army's (PLA) Taiwan invasion force was reorganized into the PLA North East Frontier Force. China justified its entry into the war as a response to "American aggression in the guise of the UN".
  Fact 1.0: On 27 June 1950, two days after the KPA invaded, President Truman dispatched the United States Seventh Fleet to the Taiwan Strait.
  Fact 1.1: Truman dispatched the Seventh Fleet three months before the Chinese entered the war.
  Fact 1.2: Truman dispatched the Seventh Fleet to prevent hostilities between the Nationalist Republic of China (Taiwan) and the People's Republic of China (PRC).
  Fact 1.3: On 4 August 1950, with the PRC invasion of Taiwan aborted, Mao Zedong reported to the Politburo that he would intervene in Korea when the People's Liberation Army's (PLA) Taiwan invasion force was reorganized into the PLA North East Frontier Force.
  Fact 1.4: China justified its entry into the war as a response to "American aggression in the guise of the UN".
Sentence 2: Trotsky, and others, believed that the revolution could only succeed in Russia as part of a world revolution. Lenin wrote extensively on the matter and famously declared that Imperialism was the highest stage of capitalism. However, after Lenin's death, Joseph Stalin established 'socialism in one country' for the Soviet Union, creating the model for subsequent inward looking Stalinist states and purging the early Internationalist elements. The internationalist tendencies of the early revolution would be abandoned until they returned in the framework of a client state in competition with the Americans during the Cold War. With the beginning of the new era, the after Stalin period called the "thaw", in the late 1950s, the new political leader Nikita Khrushchev put even more pressure on the Soviet-American relations starting a new wave of anti-imperialist propaganda. In his speech on the UN conference in 1960, he announced the continuation of the war on imperialism, stating that soon the people of different countries will come together and overthrow their imperialist leaders. Although the Soviet Union declared itself anti-imperialist, critics argue that it exhibited tendencies common to historic empires. Some scholars hold that the Soviet Union was a hybrid entity containing elements common to both multinational empires and nation states. It has also been argued that the USSR practiced colonialism as did other imperial powers and was carrying on the old Russian tradition of expansion and control. Mao Zedong once argued that the Soviet Union had itself become an imperialist power while maintaining a socialist façade. Moreover, the ideas of imperialism were widely spread in action on the higher levels of government. Non Russian Marxists within the Russian Federation and later the USSR, like Sultan Galiev and Vasyl Shakhrai, considered the Soviet Regime a renewed version of the Russian imperialism and colonialism.
  Fact 2.0: Trotsky, and others, believed that the revolution could only succeed in Russia as part of a world revolution.
  Fact 2.1: Lenin wrote extensively on the matter.
  Fact 2.2: Lenin famously declared that Imperialism was the highest stage of capitalism.
  Fact 2.3: After Lenin's death, Joseph Stalin established 'socialism in one country' for the Soviet Union.
  Fact 2.4: Stalin's 'socialism in one country' created the model for subsequent inward looking Stalinist states.
  Fact 2.5: Stalin's 'socialism in one country' purged the early Internationalist elements.
  Fact 2.6: The internationalist tendencies of the early revolution were abandoned until they returned in the framework of a client state in competition with the Americans during the Cold War.
  Fact 2.7: In the late 1950s, in the after Stalin period called the "thaw", the new political leader Nikita Khrushchev put even more pressure on Soviet-American relations.
  Fact 2.8: Khrushchev started a new wave of anti-imperialist propaganda.
  Fact 2.9: In his speech on the UN conference in 1960, Khrushchev announced the continuation of the war on imperialism.
  Fact 2.10: Khrushchev stated that soon the people of different countries will come together and overthrow their imperialist leaders.
  Fact 2.11: Although the Soviet Union declared itself anti-imperialist, critics argue that it exhibited tendencies common to historic empires.
  Fact 2.12: Some scholars hold that the Soviet Union was a hybrid entity containing elements common to both multinational empires and nation states.
  Fact 2.13: It has been argued that the USSR practiced colonialism as did other imperial powers.
  Fact 2.14: It has been argued that the USSR was carrying on the old Russian tradition of expansion and control.
  Fact 2.15: Mao Zedong once argued that the Soviet Union had itself become an imperialist power while maintaining a socialist façade.
  Fact 2.16: The ideas of imperialism were widely spread in action on the higher levels of government.
  Fact 2.17: Non-Russian Marxists within the Russian Federation and later the USSR, like Sultan Galiev and Vasyl Shakhrai, considered the Soviet Regime a renewed version of Russian imperialism and colonialism.

Retrieved items:
<item 1>
Korean War
In April 1950, Stalin gave Kim permission to invade the South under the condition that Mao would agree to send reinforcements if they became needed. Stalin made
it clear that Soviet forces would not openly engage in combat, to avoid a direct war with the Americans. Kim met with Mao in May 1950. Mao was concerned that
the Americans would intervene but agreed to support the North Korean invasion. China desperately needed the economic and military aid promised by the Soviets.
At that time, the Chinese were in the process of demobilizing half of the PLA's 5.6 million soldiers. However, Mao sent more ethnic Korean PLA veterans to Korea
and promised to move an army closer to the Korean border. Once Mao's commitment was secured, preparations for war accelerated.
</item 1>

<item 2>
Korean War
On 27 June 1950, two days after the KPA invaded and three months before the Chinese entered the war, President Truman dispatched the United States Seventh Fleet
to the Taiwan Strait, to prevent hostilities between the Nationalist Republic of China (Taiwan) and the People's Republic of China (PRC). On 4 August 1950, with
the PRC invasion of Taiwan aborted, Mao Zedong reported to the Politburo that he would intervene in Korea when the People's Liberation Army's (PLA) Taiwan
invasion force was reorganized into the PLA North East Frontier Force. China justified its entry into the war as a response to "American aggression in the guise
of the UN".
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
Zhdanov Doctrine
The Zhdanov Doctrine (also called Zhdanovism or Zhdanovshchina; ) was a Soviet cultural doctrine developed by Central Committee secretary Andrei Zhdanov in
1946. It proposed that the world was divided into two camps: the "imperialistic", headed by the United States; and "democratic", headed by the Soviet Union. The
main principle of the Zhdanov doctrine was often summarized by the phrase "The only conflict that is possible in Soviet culture is the conflict between good and
best". Zhdanovism soon became a Soviet cultural policy, meaning that Soviet artists, writers and intelligentsia in general had to conform to the party line in
their creative works. Under this policy, artists who failed to comply with the government's wishes risked persecution. The policy remained in effect until the
death of Joseph Stalin in 1953.
</item 4>

<item 5>
Graph query row:
person: Victor L. Denisov
citizenship_country: Russian
related_person: None
relationship: None
place: None
</item 5>

<item 6>
Imperialism
Some scholars hold that the Soviet Union was a hybrid entity containing elements common to both multinational empires and nation states. It has also been argued
that the USSR practiced colonialism as did other imperial powers and was carrying on the old Russian tradition of expansion and control. Mao Zedong once argued
that the Soviet Union had itself become an imperialist power while maintaining a socialist façade. Moreover, the ideas of imperialism were widely spread in
action on the higher levels of government. Non Russian Marxists within the Russian Federation and later the USSR, like Sultan Galiev and Vasyl Shakhrai,
considered the Soviet Regime a renewed version of the Russian imperialism and colonialism.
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
Imperialism
Trotsky, and others, believed that the revolution could only succeed in Russia as part of a world revolution. Lenin wrote extensively on the matter and famously
declared that Imperialism was the highest stage of capitalism. However, after Lenin's death, Joseph Stalin established 'socialism in one country' for the Soviet
Union, creating the model for subsequent inward looking Stalinist states and purging the early Internationalist elements. The internationalist tendencies of the
early revolution would be abandoned until they returned in the framework of a client state in competition with the Americans during the Cold War. With the
beginning of the new era, the after Stalin period called the "thaw", in the late 1950s, the new political leader Nikita Khrushchev put even more pressure on the
Soviet-American relations starting a new wave of anti-imperialist propaganda. In his speech on the UN conference in 1960, he announced the continuation of the
war on imperialism, stating that soon the people of different countries will come together and overthrow their imperialist leaders. Although the Soviet Union
declared itself anti-imperialist, critics argue that it exhibited tendencies common to historic empires.
</item 8>

<item 9>
Korean War
A major consideration was the possible Soviet reaction in the event that the US intervened. The Truman administration was fretful that a war in Korea was a
diversionary assault that would escalate to a general war in Europe once the United States committed in Korea. At the same time, "[t]here was no suggestion from
anyone that the United Nations or the United States could back away from [the conflict]". Yugoslavia–a possible Soviet target because of the Tito-Stalin
Split—was vital to the defense of Italy and Greece, and the country was first on the list of the National Security Council's post-North Korea invasion list of
"chief danger spots". Truman believed if aggression went unchecked a chain reaction would be initiated that would marginalize the United Nations and encourage
Communist aggression elsewhere. The UN Security Council approved the use of force to help the South Koreans and the US immediately began using what air and
naval forces that were in the area to that end. The Administration still refrained from committing on the ground because some advisers believed the North
Koreans could be stopped by air and naval power alone.
</item 9>

<item 10>
Korean War
On 25 June 1950, the United Nations Security Council unanimously condemned the North Korean invasion of the Republic of Korea, with UN Security Council
Resolution 82. The Soviet Union, a veto-wielding power, had boycotted the Council meetings since January 1950, protesting that the Republic of China (Taiwan),
not the People's Republic of China, held a permanent seat in the UN Security Council. After debating the matter, the Security Council, on 27 June 1950,
published Resolution 83 recommending member states provide military assistance to the Republic of Korea. On 27 June President Truman ordered U.S. air and sea
forces to help the South Korean regime. On 4 July the Soviet Deputy Foreign Minister accused the United States of starting armed intervention on behalf of South
Korea.
</item 10>
=== END ITEM id=7e18afa5fa1e1e4e ===

=== ITEM id=ad3545047ee0ae8a ===
Gold sentences and facts:
Sentence 0: Jamie John Ward (born 12 May 1986) is an English-born Northern Irish professional footballer who plays as a striker or a winger. Born in Birmingham he began his career with his home-town club Aston Villa but failed to break into the first team and following a spell on loan at Stockport County he joined Torquay United. From there Ward had signed first for Chesterfield and then Sheffield United before joining Derby County in 2011 and later Nottingham Forest in 2015. Qualifying through his grandfather, he plays for the Northern Ireland national team.
  Fact 0.0: Jamie John Ward was born on 12 May 1986.
  Fact 0.1: Jamie John Ward is an English-born Northern Irish professional footballer.
  Fact 0.2: Jamie John Ward plays as a striker or a winger.
  Fact 0.3: Jamie John Ward was born in Birmingham.
  Fact 0.4: Jamie John Ward began his career with his home-town club Aston Villa.
  Fact 0.5: Jamie John Ward failed to break into Aston Villa's first team.
  Fact 0.6: Following a spell on loan at Stockport County, Jamie John Ward joined Torquay United.
  Fact 0.7: Jamie John Ward signed first for Chesterfield.
  Fact 0.8: Jamie John Ward then signed for Sheffield United.
  Fact 0.9: Jamie John Ward joined Derby County in 2011.
  Fact 0.10: Jamie John Ward later joined Nottingham Forest in 2015.
  Fact 0.11: Jamie John Ward qualified to play for Northern Ireland through his grandfather.
  Fact 0.12: Jamie John Ward plays for the Northern Ireland national team.
Sentence 1: Forest were founder members of the Football Alliance in 1889 before joining the Football League in 1892. They have since mostly competed in the top two League tiers except five seasons in the third tier. Forest won the FA Cup in 1898 and 1959. Their most successful period was in the management reign of Brian Clough and Peter Taylor between 1976 and 1982. With Forest they won the 1977 -- 78 Football League title followed by the 1979 and 1980 European Cups. They also won two Football League Cups at Forest together. After Taylor left Clough won two more League Cups and two Full Members Cups.
  Fact 1.0: Nottingham Forest were founder members of the Football Alliance in 1889.
  Fact 1.1: Nottingham Forest joined the Football League in 1892.
  Fact 1.2: Nottingham Forest have since mostly competed in the top two League tiers.
  Fact 1.3: Nottingham Forest spent five seasons in the third tier.
  Fact 1.4: Nottingham Forest won the FA Cup in 1898.
  Fact 1.5: Nottingham Forest won the FA Cup in 1959.
  Fact 1.6: Nottingham Forest's most successful period was the management reign of Brian Clough and Peter Taylor between 1976 and 1982.
  Fact 1.7: Under Clough and Taylor, Nottingham Forest won the 1977–78 Football League title.
  Fact 1.8: Under Clough and Taylor, Nottingham Forest won the 1979 European Cup.
  Fact 1.9: Under Clough and Taylor, Nottingham Forest won the 1980 European Cup.
  Fact 1.10: Under Clough and Taylor, Nottingham Forest won two Football League Cups.
  Fact 1.11: After Taylor left, Clough won two more League Cups.
  Fact 1.12: After Taylor left, Clough won two Full Members Cups.

Retrieved items:
<item 1>
1959 FA Cup Final
1959 FA Cup Final Event 1958 -- 59 FA Cup Nottingham Forest Luton Town Date 2 May 1959 Venue Wembley Stadium, London Referee Jack Clough (Bolton) Attendance
100,000 ← 1958 1960 →
</item 1>

<item 2>
1914 FA Cup Final
The 1914 FA Cup Final was a football match between Burnley and Liverpool on 25 April 1914 at Crystal Palace, London. It was the final match of the 1913–14 FA
Cup, the 43rd season of the country's primary cup competition, the Football Association Challenge Cup, better known as the FA Cup. Both teams were appearing in
their first final.
</item 2>

<item 3>
1985 FA Cup Final
Late in the second half, Kevin Moran of Manchester United was sent off for a professional foul on Peter Reid, who was clean through on goal. He became the first
player to be dismissed in an FA Cup Final. Television cameras revealed that he had gone for the ball, and not for Peter Reid in the offending tackle. He was
later presented with the winner's medal that had at first been withheld. Had Everton won the match they would have completed an unprecedented Treble of League,
FA Cup and European Cup Winners' Cup.
</item 3>

<item 4>
Jamie Ward
Jamie John Ward (born 12 May 1986) is an English-born Northern Irish professional footballer who plays as a striker or a winger. Born in Birmingham he began his
career with his home-town club Aston Villa but failed to break into the first team and following a spell on loan at Stockport County he joined Torquay United.
From there Ward had signed first for Chesterfield and then Sheffield United before joining Derby County in 2011 and later Nottingham Forest in 2015. Qualifying
through his grandfather, he plays for the Northern Ireland national team.
</item 4>

<item 5>
FA Cup
The final has never been contested by two teams from outside the top division and there have only been eight winners who weren't in the top flight: Notts County
(1894); Tottenham Hotspur (1901); Wolverhampton Wanderers (1908); Barnsley (1912); West Bromwich Albion (1931); Sunderland (1973), Southampton (1976) and West
Ham United (1980). With the exception of Tottenham, these clubs were all playing in the second tier (the old Second Division) - Tottenham were playing in the
Southern League and were only elected to the Football League in 1908, meaning they are the only non-league winners of the FA Cup. Other than Tottenham's
victory, only 24 finalists have come from outside English football's top tier, with a record of 7 wins and 17 runners-up: and none at all from the third tier or
lower, Southampton (1902) being the last finalist from outside the top two tiers.
</item 5>

<item 6>
1872 FA Cup Final
The 1872 FA Cup Final was a football match between Wanderers and Royal Engineers on 16 March 1872 at Kennington Oval in London. It was the final of the first
staging of the Football Association Challenge Cup (known in the modern era as the FA Cup), which became the primary cup competition in English football and the
oldest football competition in the world. Fifteen teams entered the competition in its first season and, due to the rules in place at the time, Wanderers
reached the final having won only one match in the four preceding rounds. In the semi-finals, they drew with the Scottish club Queen's Park, but reached the
final when the Scots withdrew from the competition as they could not afford to return to London for a replay.
</item 6>

<item 7>
2017–18 FA Cup
The draw for the quarter - finals took place on 17 February 2018 at 20: 00 GMT and was broadcast live on BT Sport, the BBC Sport website and app, and BBC Radio
5 Live. This round included one team from Level 3 still in the competition, Wigan Athletic, who were the lowest - ranked team in this round.
</item 7>

<item 8>
1931 FA Cup Final
The 1931 FA Cup Final was a football match between West Bromwich Albion and Birmingham, played on 25 April 1931 at the original Wembley Stadium in London. The
showpiece event was the final match of the 1930–31 staging of English football's primary cup competition, the Football Association Challenge Cup (better known
as the FA Cup). The match was the 56th FA Cup Final, the ninth to be played at Wembley.
</item 8>

<item 9>
Manchester United F.C.
Despite major signings, including Joe Jordan, Gordon McQueen, Gary Bailey, and Ray Wilkins, the team failed to achieve any significant results; they finished in
the top two in 1979–80 and lost to Arsenal in the 1979 FA Cup Final. Sexton was dismissed in 1981, even though the team won the last seven games under his
direction. He was replaced by Ron Atkinson, who immediately broke the British record transfer fee to sign Bryan Robson from West Bromwich Albion. Under
Atkinson, Manchester United won the FA Cup twice in three years – in 1983 and 1985. In 1985–86, after 13 wins and two draws in its first 15 matches, the club
was favourite to win the league, but finished in fourth place. The following season, with the club in danger of relegation by November, Atkinson was dismissed.
</item 9>

<item 10>
FA Cup
Chasetown, whilst playing at Level 8 of English football during the 2007–08 competition, are the lowest-ranked team to play in the Third Round Proper (final 64,
of 731 teams entered that season). Chasetown was then a member of the Southern League Division One Midlands (a lower level within the Southern Football League),
when they lost to Football League Championship (Level 2) team Cardiff City, the eventual FA Cup runners-up that year. Their success earned the lowly
organisation over £60,000 in prize money.
</item 10>

<item 11>
1936 FA Cup Final
The 1936 FA Cup Final was a football match between Arsenal and Sheffield United on 25 April 1936 at Wembley. The showpiece match of English football's primary
cup competition, the Football Association Challenge Cup (better known as the FA Cup), it was the 61st Cup final, and the fourteenth at the national stadium.
</item 11>

<item 12>
Gareth Southgate
He won the League Cup with both Aston Villa and Middlesbrough (in 1995 -- 96 and 2003 -- 04 respectively), and captained Crystal Palace to win the First
Division championship in 1993 -- 94. He also played in the 2000 FA Cup Final for Villa and the 2006 UEFA Cup Final for Middlesbrough. Internationally, Southgate
made 57 appearances for the England national team between 1995 and 2004, featuring in the 1998 FIFA World Cup and both the 1996 and 2000 European Championships.
His playing career ended in May 2006 at the age of 35, and after more than 500 league appearances.
</item 12>

<item 13>
Nottingham Forest F.C.
Forest were founder members of the Football Alliance in 1889 before joining the Football League in 1892. They have since mostly competed in the top two League
tiers except five seasons in the third tier. Forest won the FA Cup in 1898 and 1959. Their most successful period was in the management reign of Brian Clough
and Peter Taylor between 1976 and 1982. With Forest they won the 1977 -- 78 Football League title followed by the 1979 and 1980 European Cups. They also won two
Football League Cups at Forest together. After Taylor left Clough won two more League Cups and two Full Members Cups.
</item 13>

<item 14>
1976 FA Cup Final
United had finished third in the First Division that season, and were strong favourites, while unfancied Southampton had finished sixth in the Second Division.
In one of the biggest shocks in the history of the final, Southampton won 1 -- 0 through an 83rd - minute goal from Bobby Stokes. It was the first time
Southampton won a major trophy.
</item 14>

<item 15>
1894–95 FA Cup
The Trophy was stolen from a display in the shop window of W. Shillcock (a football fitter) in Newton Row, Birmingham, after the Final and never recovered
despite a £10 reward. According to the Police, it was taken sometime between 21:30 on Wednesday 11 September and 7:30 the following morning, along with cash
from a drawer. The cup was replaced by a copy of the original, made by Howard Vaughton, the former Aston Villa player and England international, who had opened
a silversmith's business after his retirement from the game.
</item 15>

<item 16>
FA Cup
The FA Cup winners qualify for the following season's UEFA Europa League (formerly named the UEFA Cup; until 1998 they entered the Cup Winners' Cup instead).
This European place applies even if the team is relegated or is not in the English top flight. In the past, if the FA Cup winning team also qualified for the
following season's Champions League or Europa League through their league position, then the losing FA Cup finalist was given the Europa League place instead.
FA Cup winners enter the Europa League at the group stage. Losing finalists, if they entered the Europa League, began earlier, at the play-off or third
qualifying round stage. From the 2015–16 UEFA Europa League season, however, UEFA will not allow the runners-up to qualify for the Europa League through the
competition.
</item 16>

<item 17>
Second City derby
Date Venue Home team Score Competition Round Attendance 5 November 1887 Wellington Road Aston Villa 4 -- 0 FA Cup 2nd Round 23 March 1901 Muntz Street Small
Heath 0 -- 0 FA Cup Quarter Final 27 March 1901 Villa Park Aston Villa 1 -- 0 FA Cup Quarter Final replay 23 May 1963 St Andrew's Birmingham City 3 -- 1 League
Cup Final 1st leg 31,850 27 May 1963 Villa Park Aston Villa 0 -- 0 League Cup Final 2nd leg 37,921 27 September 1988 St Andrew's Birmingham City 0 -- 2 League
Cup 2nd Round 1st leg 12 October 1988 Villa Park Aston Villa 5 -- 0 League Cup 2nd Round 2nd leg 9 November 1988 Villa Park Aston Villa 6 -- 0 Full Members Cup
1st Round 8,324 21 September 1993 St Andrew's Birmingham City 0 -- 1 League Cup 2nd Round 1st leg 27,
</item 17>

<item 18>
1951 FA Cup Final
The 1951 FA Cup Final was contested by Newcastle United and Blackpool at Wembley on 28 April 1951. Newcastle won 2–0, with both goals scored by Jackie Milburn.
</item 18>

<item 19>
1923 FA Cup Final
The 1923 FA Cup Final was an association football match between Bolton Wanderers and West Ham United on 28 April 1923 at the original Wembley Stadium in London.
The showpiece match of English football's primary cup competition, the Football Association Challenge Cup (better known as the FA Cup), it was the first
football match to be played at Wembley Stadium. King George V was in attendance to present the trophy to the winning team.
</item 19>

<item 20>
2005 FA Cup Final
The 2005 FA Cup Final was a football match played between Arsenal and Manchester United on 21 May 2005 at the Millennium Stadium, Cardiff. It was the final
match of the 2004 -- 05 FA Cup, the 124th season of English football's primary cup competition, the FA Cup. Arsenal became the first team to win the FA Cup via
a penalty shoot - out, despite being outplayed throughout the game, after neither side managed to score in the initial 90 minutes or in 30 minutes of extra
time. The shoot - out finished 5 -- 4 to Arsenal, with Patrick Vieira scoring the winning penalty after Paul Scholes' shot was saved by Arsenal goalkeeper Jens
Lehmann.
</item 20>
=== END ITEM id=ad3545047ee0ae8a ===

=== ITEM id=733014f8142ee7c9 ===
Gold sentences and facts:
Sentence 0: The group contained renowned artists such as Laura Knight (who kept a studio in the village with her husband and fellow painter Harold Knight), Frederick W. Jackson, Edward E. Anderson, Joseph R. Bagshawe, Thomas Barrett and James W. Booth.
  Fact 0.0: The group contained renowned artists such as Laura Knight.
  Fact 0.1: Laura Knight kept a studio in the village with her husband and fellow painter Harold Knight.
  Fact 0.2: The group contained Frederick W. Jackson.
  Fact 0.3: The group contained Edward E. Anderson.
  Fact 0.4: The group contained Joseph R. Bagshawe.
  Fact 0.5: The group contained Thomas Barrett.
  Fact 0.6: The group contained James W. Booth.
Sentence 1: Ruby Loftus Screwing a Breech Ring is a 1943 painting by the British painter Laura Knight depicting a young woman, Ruby Loftus (1921–2004), working at an industrial lathe as part of the British war effort in World War II. The painting was commissioned by the War Artists' Advisory Committee (WAAC), and is now part of the Imperial War Museum's art collection. The painting brought instant fame to Loftus, and has been likened to the American figure of "Rosie the Riveter".
  Fact 1.0: Ruby Loftus Screwing a Breech Ring is a 1943 painting by the British painter Laura Knight.
  Fact 1.1: The painting depicts a young woman, Ruby Loftus (1921–2004), working at an industrial lathe as part of the British war effort in World War II.
  Fact 1.2: The painting was commissioned by the War Artists' Advisory Committee (WAAC).
  Fact 1.3: The painting is now part of the Imperial War Museum's art collection.
  Fact 1.4: The painting brought instant fame to Loftus.
  Fact 1.5: The painting has been likened to the American figure of 'Rosie the Riveter'.

Retrieved items:
<item 1>
Portrait of Greta Moll
Portrait of Greta Moll is a painting by Henri Matisse from 1908. It is part of the National Gallery collection and is on display at the National Gallery in
London.
</item 1>

<item 2>
Louis Dubrau
The daughter of Catherine Desmedt, a native of Belgium, and She was born in Brussels. Her father, a native of the Lorraine region of France, committed suicide
when she was two years old. She was educated at the Sorbonne and the Collège de France in Paris. She published her first poem in 1934 in the literary magazine
"Le Thyrse" under the name Louis Dubrau. She wrote under a masculine name to avoid any bias of the critics towards women; Dubrau was the name of her father's
mother. In 1935, she married Fernand Janson.
</item 2>

<item 3>
Found Drowned
Found Drowned is an oil painting by George Frederic Watts, c. 1850, inspired by Thomas Hood's 1844 poem "The Bridge of Sighs".
</item 3>

<item 4>
Clara Peeters
Clara Peeters (fl. 1607–1621) was a still-life painter who came from Antwerp and trained in the tradition of Flemish Baroque painting, but probably made her
career mostly in the new Dutch Republic, as part of Dutch Golden Age painting. Many aspects of her life and work remain very unclear, especially outside the
period 1607 to 1621 from which period dated paintings are known. As Seymour Slive puts it "Not a single uncontested document has surfaced about her life but
there is reason to believe she was active in both Flanders and Holland."
</item 4>

<item 5>
Ruby Loftus Screwing a Breech Ring
Ruby Loftus Screwing a Breech Ring is a 1943 painting by the British painter Laura Knight depicting a young woman, Ruby Loftus (1921–2004), working at an
industrial lathe as part of the British war effort in World War II. The painting was commissioned by the War Artists' Advisory Committee (WAAC), and is now part
of the Imperial War Museum's art collection. The painting brought instant fame to Loftus, and has been likened to the American figure of "Rosie the Riveter".
</item 5>

<item 6>
Harold Owen
(William) Harold Owen (5 September 1897 - 26 November 1971) was the younger brother and biographer of the English poet and soldier, Wilfred Owen. He was born at
the home of his paternal grandparents in Canon Street, Shrewsbury, Shropshire, where his parents and older siblings then lodged before his father moved on
promotion to a station master's post at Birkenhead in 1898.
</item 6>

<item 7>
Staithes group
The group contained renowned artists such as Laura Knight (who kept a studio in the village with her husband and fellow painter Harold Knight), Frederick W.
Jackson, Edward E. Anderson, Joseph R. Bagshawe, Thomas Barrett and James W. Booth.
</item 7>

<item 8>
Woman with a Lute
Woman with a Lute, also known as Woman with a Lute Near a Window, is a painting created about 1662–1663 by Dutch painter Johannes Vermeer and now at the
Metropolitan Museum of Art in New York.
</item 8>

<item 9>
Emmett Williams
Emmett Williams (4 April 1925 – 14 February 2007) was an American poet and visual artist. He was married to British visual artist Ann Nöel.
</item 9>

<item 10>
John Everett Millais
Sir John Everett Millais, 1st Baronet ( , ; 8 June 1829 – 13 August 1896) was an English painter and illustrator who was one of the founders of the
Pre-Raphaelite Brotherhood. He was a child prodigy who, aged eleven, became the youngest student to enter the Royal Academy Schools. The Pre-Raphaelite
Brotherhood was founded at his family home in London, at 83 Gower Street (now number 7). Millais became the most famous exponent of the style, his painting
"Christ in the House of His Parents" (1850) generating considerable controversy, and painting perhaps the embodiment of the school, "Ophelia", in 1850-51.
</item 10>
=== END ITEM id=733014f8142ee7c9 ===

=== ITEM id=951fccf5691b5ecf ===
Gold sentences and facts:
Sentence 0: Sno*Drift is a rally racing event held in Montmorency County, Michigan, annually, with headquarters in Atlanta, Michigan. The event is currently the first Rally America National Rally Championship event of the season. Currently the event is organized into three distinct rallies: the national championship event covering both days of rallying, and two regional rally events each covering one of the two days. Competitors may be entered in any or all of these events simultaneously.
  Fact 0.0: Sno*Drift is a rally racing event held annually in Montmorency County, Michigan.
  Fact 0.1: Sno*Drift has headquarters in Atlanta, Michigan.
  Fact 0.2: Sno*Drift is currently the first Rally America National Rally Championship event of the season.
  Fact 0.3: Sno*Drift is currently organized into three distinct rallies.
  Fact 0.4: One of the three Sno*Drift rallies is the national championship event covering both days of rallying.
  Fact 0.5: Two regional rally events each cover one of the two days of rallying.
  Fact 0.6: Competitors may be entered in any or all of the Sno*Drift events simultaneously.
Sentence 1: The largest municipality by population in Georgia is Atlanta with 420,003 residents, and the smallest municipality by population is Edge Hill with 24 residents. The largest municipality by land area is Augusta, a consolidated city - county, which spans 302.47 sq mi (783.4 km), while Edge Hill and Santa Claus are tied for the smallest at 0.18 sq mi (0.47 km) each.
  Fact 1.0: The largest municipality by population in Georgia is Atlanta, with 420,003 residents.
  Fact 1.1: The smallest municipality by population in Georgia is Edge Hill, with 24 residents.
  Fact 1.2: The largest municipality by land area in Georgia is Augusta.
  Fact 1.3: Augusta is a consolidated city-county.
  Fact 1.4: Augusta spans 302.47 sq mi (783.4 km).
  Fact 1.5: Edge Hill and Santa Claus are tied for the smallest municipality by land area in Georgia.
  Fact 1.6: Edge Hill covers 0.18 sq mi (0.47 km).
  Fact 1.7: Santa Claus covers 0.18 sq mi (0.47 km).
Sentence 2: WSFN (790 AM) is a sports radio station in Brunswick, Georgia. WSFN programming is simulcast on WFNS 1350 AM and W279BC 103.7 FM. Southern Media Interactive LLC also owns WSEG at Savannah and WFNS at Blackshear.
  Fact 2.0: WSFN (790 AM) is a sports radio station in Brunswick, Georgia.
  Fact 2.1: WSFN programming is simulcast on WFNS 1350 AM.
  Fact 2.2: WSFN programming is simulcast on W279BC 103.7 FM.
  Fact 2.3: Southern Media Interactive LLC also owns WSEG at Savannah.
  Fact 2.4: Southern Media Interactive LLC also owns WFNS at Blackshear.
Sentence 3: Alpena Power Company is a public utility company that provides electricity to most of Alpena County, Michigan, as well as southeastern Presque Isle County and the village of Hillman, in Montmorency County. The headquarters are located in Alpena, Michigan. The company was founded in 1881 by George N. Fletcher.
  Fact 3.0: Alpena Power Company is a public utility company.
  Fact 3.1: Alpena Power Company provides electricity to most of Alpena County, Michigan.
  Fact 3.2: Alpena Power Company provides electricity to southeastern Presque Isle County.
  Fact 3.3: Alpena Power Company provides electricity to the village of Hillman, in Montmorency County.
  Fact 3.4: The headquarters of Alpena Power Company are located in Alpena, Michigan.
  Fact 3.5: Alpena Power Company was founded in 1881.
  Fact 3.6: Alpena Power Company was founded by George N. Fletcher.

Retrieved items:
<item 1>
WGSX
WGSX (104.3 FM) is a radio station licensed to Lynn Haven, Florida, United States. The station serves the Panama City area. The station is owned by Horizon
Broadcasting Company, Inc.
</item 1>

<item 2>
WNFL
WNFL (1440 AM) is an American all-sports radio station located in Green Bay, Wisconsin. The station is locally owned and operated by Midwest Communications,
which owns six other stations in Northeast Wisconsin. WNFL is an affiliate of Fox Sports Radio, carrying much of their line-up. It airs one minute news updates
from CBS at approximately 45 minutes past the hour. In addition to the station's sports-talk offerings, WNFL airs Milwaukee Bucks basketball play-by-play and
local high school football and basketball games. Milwaukee Brewers baseball games during the work week are also on WNFL, with night and weekend games on sister
station WTAQ.
</item 2>

<item 3>
WWBN
WWBN (101.5 FM, "Banana 101.5"), is a radio station broadcasting rock music to Flint and The Thumb areas of Michigan. Syndicated shows on Banana include the
morning comedy program "The Free Beer and Hot Wings Show", and music programs "Loudwire Nights with Toni Gonzalez " and "Hard Drive with Lou Brutus". It is also
the home of the weekly coach's show of the Ontario Hockey League's Flint Firebirds. It is owned by Townsquare Media and is a member of the Michigan Association
of Broadcasters.
</item 3>

<item 4>
WSFN
WSFN (790 AM) is a sports radio station in Brunswick, Georgia. WSFN programming is simulcast on WFNS 1350 AM and W279BC 103.7 FM. Southern Media Interactive LLC
also owns WSEG at Savannah and WFNS at Blackshear.
</item 4>

<item 5>
Pinellas County, Florida
Pinellas County is a county located in the state of Florida. As of the 2010 census, the population was 916,542. The county is part of the Tampa -- St.
Petersburg -- Clearwater, Florida Metropolitan Statistical Area. Clearwater is the county seat, and St. Petersburg is the largest city.
</item 5>

<item 6>
WFMK
WFMK (99.1 FM) is an adult contemporary radio station licensed to East Lansing, Michigan and serving the Lansing radio market. The station is owned by
Townsquare Media and broadcasts in HD radio.
</item 6>

<item 7>
WCNV
WCNV is a Public Radio formatted broadcast radio station licensed to Heathsville, Virginia, serving the Kilmarnock/Warsaw area. WCNV is owned and operated by
Commonwealth Public Broadcasting Corporation and is a repeater station of WCVE-FM.
</item 7>

<item 8>
WFBG
WFBG (1290 AM) is a news/talk radio station broadcasting in Altoona, Pennsylvania. WFBG originally broadcast on the frequency of 1310 kilohertz and was known as
"The Voice of the Alleghenies".
</item 8>

<item 9>
Mecklenburg County, North Carolina
Mecklenburg County is a county located on the border in the southwestern part of the state of North Carolina, in the United States. As of the 2010 census, the
population was 919,628. It increased to 1,034,070 as of the 2015 estimate, making it the most populous county in North Carolina and the first county in the
Carolinas to surpass 1 million in population. Its county seat and largest city is Charlotte.
</item 9>

<item 10>
WFFG-FM
WFFG-FM (100.3 FM), known as "Froggy 100.3", is a country music radio station in the United States, licensed to Warrensburg, New York, and owned by Pamal
Broadcasting. The station broadcasts 24 hours a day on 100.3 MHz with 1,450 watts effective radiated power from a transmitter located near Black Spruce mountain
in the town of Warrensburg, Warren County, New York. (shared with WCKM-FM, WCQL and the former location of WNYQ, now WQSH in the Albany market), and serves the
Adirondack Region and the Capital District of New York.
</item 10>
=== END ITEM id=951fccf5691b5ecf ===

=== ITEM id=07fea4aea4b914e2 ===
Gold sentences and facts:
Sentence 0: Patabendi Don Jinadasa Nandasiri Wijeweera (; 14 July 1943 – 13 November 1989) known as Rohana Wijeweera, was a Sri Lankan Marxist politician, revolutionary and the founding leader of the Janatha Vimukthi Peramuna. Wijeweera led the party in two unsuccessful insurrections in Sri Lanka, in 1971 and 1987 to 1989.
  Fact 0.0: Patabendi Don Jinadasa Nandasiri Wijeweera was born on 14 July 1943.
  Fact 0.1: Patabendi Don Jinadasa Nandasiri Wijeweera died on 13 November 1989.
  Fact 0.2: Patabendi Don Jinadasa Nandasiri Wijeweera was known as Rohana Wijeweera.
  Fact 0.3: Rohana Wijeweera was a Sri Lankan Marxist politician.
  Fact 0.4: Rohana Wijeweera was a revolutionary.
  Fact 0.5: Rohana Wijeweera was the founding leader of the Janatha Vimukthi Peramuna.
  Fact 0.6: Rohana Wijeweera led the Janatha Vimukthi Peramuna in two unsuccessful insurrections in Sri Lanka.
  Fact 0.7: The first insurrection led by Rohana Wijeweera took place in 1971.
  Fact 0.8: The second insurrection led by Rohana Wijeweera took place from 1987 to 1989.
Sentence 1: Dimuthu Bandara Abayakoon (born September 6, 1971) is a Sri Lankan politician, belonging to the Janatha Vimukthi Peramuna. In the 2004 election he was elected as a representative of Kandy District in the Parliament of Sri Lanka, standing as a United People's Freedom Alliance candidate. He resides in Kandy.
  Fact 1.0: Dimuthu Bandara Abayakoon was born on September 6, 1971.
  Fact 1.1: Dimuthu Bandara Abayakoon is a Sri Lankan politician.
  Fact 1.2: Dimuthu Bandara Abayakoon belongs to the Janatha Vimukthi Peramuna.
  Fact 1.3: Dimuthu Bandara Abayakoon was elected in the 2004 election as a representative of Kandy District in the Parliament of Sri Lanka.
  Fact 1.4: Dimuthu Bandara Abayakoon stood in the 2004 election as a United People's Freedom Alliance candidate.
  Fact 1.5: Dimuthu Bandara Abayakoon resides in Kandy.

Retrieved items:
<item 1>
Dalit Buddhist movement
The Dalit Buddhist movement (also known as Neo-Buddhist movement) is a socio - political movement by Dalits in India started by B.R. Ambedkar. It radically
re-interpreted Buddhism and created a new school of Buddhism called Navayana. The movement has sought to be a socially and politically engaged form of Buddhism.
</item 1>

<item 2>
Sri Lanka Matha
There are differing accounts as to the origin of the Sri Lanka Matha. The most widely held view is that Sri Lankan composer Ananda Samarakoon wrote the music
and lyrics to the song inspired / influenced by Bengali poet Rabindranath Tagore. A minority suggest that Tagore wrote the anthem in full. Some have suggested
that Tagore wrote the music whilst Samarakoon wrote the lyrics. Samarakoon had been a pupil of Tagore at Visva - Bharati University, Santiniketan. After
returning to Ceylon Samarakoon taught music at Mahinda College, Galle. The song, which was then known as Namo Namo Mata, was first sung by students at Mahinda
College. After it was sung by the choir from Musaeus College, Colombo at a public event it became hugely popular in Ceylon and was widely played on radio.
</item 2>

<item 3>
Shiromaniam Madhavan
Shiromaniam Madhavan (1944 - 29 June 1994), son of a founding member of the National Federation Party (NFP), was a Fiji Indian politician who served in the
Labasa Town Council and the House of Representatives. He contested numerous elections for different political parties.
</item 3>

<item 4>
Dimuthu Bandara Abayakoon
Dimuthu Bandara Abayakoon (born September 6, 1971) is a Sri Lankan politician, belonging to the Janatha Vimukthi Peramuna. In the 2004 election he was elected
as a representative of Kandy District in the Parliament of Sri Lanka, standing as a United People's Freedom Alliance candidate. He resides in Kandy.
</item 4>

<item 5>
Basotho National Party
The Basotho National Party is a political party in Lesotho, founded in the 1959 as the Basutoland National Party by Leabua Jonathan. He was Prime Minister from
1965 until the coup of 1986.
</item 5>

<item 6>
Sri Lanka Matha
There are differing accounts as to the origin of the Sri Lanka Matha. The most widely held view is that Sri Lankan composer Ananda Samarakoon wrote the music
and lyrics to the song inspired / influenced by Bengali poet Rabindranath Tagore. A minority suggest that Tagore wrote the anthem in full. Some have suggested
that Tagore wrote the music whilst Samarakoon wrote the lyrics. Tagore being directly involved in the creation of the song has been denied by some historians
like Indian Lipi Ghosh and Sri Lankan Sandagomi Coperahewa. Samarakoon had been a pupil of Tagore at Visva - Bharati University, Santiniketan. After returning
to Ceylon Samarakoon taught music at Mahinda College, Galle. The song, which was then known as Namo Namo Mata, was first sung by students at Mahinda College.
After it was sung by the choir from Musaeus College, Colombo at a public event it became hugely popular in Ceylon and was widely played on radio.
</item 6>

<item 7>
Rohana Wijeweera
Patabendi Don Jinadasa Nandasiri Wijeweera (; 14 July 1943 – 13 November 1989) known as Rohana Wijeweera, was a Sri Lankan Marxist politician, revolutionary and
the founding leader of the Janatha Vimukthi Peramuna. Wijeweera led the party in two unsuccessful insurrections in Sri Lanka, in 1971 and 1987 to 1989.
</item 7>

<item 8>
Ar-Namys
Ar-Namys (, meaning "Dignity") is a political party in Kyrgyzstan founded on July 9, 1999 by former Prime Minister Felix Kulov. The party quickly became the
nation's leading opposition party but was barred from the 2000 parliamentary elections. However, since the party was barred its members formed a bloc with the
Democratic Movement of Kyrgyzstan. With Kulov serving time for criminal charges, the party's members worked over the next years to both clear his name and
establish a broad opposition coalition.
</item 8>

<item 9>
Teodoro Buontempo
Born in Carunchio, Chieti, graduated in accounting, Buontempo started the first political experiences in Ortona, then, in 1968, he moved to Rome where he
founded one of the first free Italian radios, "Radio Alternativa", whose headquarters in Via Sommacampagna became the focus of dozens of initiatives by the
young members of the MSI-DN party. Member of the Central Committee of the MSI-DN from the 70s, in 1981 he was elected city councilor of Rome, and promptly
re-elected until 1997. He was also member of the Italian parliament from 1992 al 2006, at first with MSI-DN, later with Alleanza Nazionale. In 2007 he came out
from the party due to disagreements with the secretary Gianfranco Fini and joined the movement La Destra in which he had the role of president until his death.
From 2010 until his death he was also assessor to the House of the Lazio Regional government under the Renata Polverini presidency.
</item 9>

<item 10>
Bodindecha
Chao Phraya Bodindecha (, , 1777–1849), personal name Sing Sinhaseni (), was one of the most prominent political and military figures of the early Bangkok
Rattanakosin Kingdom. Bodindecha was both a top military general () and Chief Minister in charge of civilian affairs as the "Akkhra Maha Senabodi" () of the
"Samuha Nayok" ) during the reign of King Rama III. He was known for putting down the Laotian Rebellion (1826–1828} (ปราบกบฎ) of Lord Anouvong of Vientiane
(เจ้าอนุวงศ์ เวียงจันทน์) and for campaigns during the Siamese-Vietnamese Wars of 1831–1834 and 1841–1845.
</item 10>
=== END ITEM id=07fea4aea4b914e2 ===

=== ITEM id=6d7684b74be8c998 ===
Gold sentences and facts:
Sentence 0: The Tucson metro area is served by many local television stations and is the 68th largest designated market area (DMA) in the U.S. with 433,310 homes (0.39% of the total U.S.). It is limited to the three counties of southeastern Arizona (Pima, Santa Cruz, and Cochise) The major television networks serving Tucson are: KVOA 4 (NBC), KGUN 9 (ABC), KMSB-TV 11 (Fox), KOLD-TV 13 (CBS), KTTU 18 (My Network TV) and KWBA 58 (The CW). KUAT-TV 6 is a PBS affiliate run by the University of Arizona (as is sister station KUAS 27).
  Fact 0.0: The Tucson metro area is served by many local television stations.
  Fact 0.1: The Tucson metro area is the 68th largest designated market area (DMA) in the U.S.
  Fact 0.2: The Tucson DMA has 433,310 homes.
  Fact 0.3: The Tucson DMA's homes are 0.39% of the total U.S.
  Fact 0.4: The Tucson DMA is limited to the three counties of southeastern Arizona: Pima, Santa Cruz, and Cochise.
  Fact 0.5: KVOA 4 is a major television station serving Tucson and is an NBC network station.
  Fact 0.6: KGUN 9 is a major television station serving Tucson and is an ABC network station.
  Fact 0.7: KMSB-TV 11 is a major television station serving Tucson and is a Fox network station.
  Fact 0.8: KOLD-TV 13 is a major television station serving Tucson and is a CBS network station.
  Fact 0.9: KTTU 18 is a major television station serving Tucson and is a My Network TV station.
  Fact 0.10: KWBA 58 is a major television station serving Tucson and is a The CW station.
  Fact 0.11: KUAT-TV 6 is a PBS affiliate.
  Fact 0.12: KUAT-TV 6 is run by the University of Arizona.
  Fact 0.13: KUAS 27 is a sister station of KUAT-TV 6.
  Fact 0.14: KUAS 27 is run by the University of Arizona.
Sentence 1: Pima County Natural Resources, Parks and Recreation is the agency within Pima County, Arizona that manages the natural resources, parks, and recreation offerings within Pima County including Tucson, AZ.
  Fact 1.0: Pima County Natural Resources, Parks and Recreation is the agency within Pima County, Arizona.
  Fact 1.1: Pima County Natural Resources, Parks and Recreation manages the natural resources within Pima County.
  Fact 1.2: Pima County Natural Resources, Parks and Recreation manages the parks within Pima County.
  Fact 1.3: Pima County Natural Resources, Parks and Recreation manages the recreation offerings within Pima County.
  Fact 1.4: The Pima County area managed by Pima County Natural Resources, Parks and Recreation includes Tucson, Arizona.
Sentence 2: Helvetia is a populated place in Pima County, Arizona, that was settled in 1891 and abandoned in the early 1920s. Helvetia is an ancient name for Switzerland.
  Fact 2.0: Helvetia is a populated place in Pima County, Arizona.
  Fact 2.1: Helvetia was settled in 1891.
  Fact 2.2: Helvetia was abandoned in the early 1920s.
  Fact 2.3: Helvetia is an ancient name for Switzerland.

Retrieved items:
<item 1>
WHVW
WHVW (950 AM) is a radio station licensed to Hyde Park, New York that is noted for its eclectic format based on old-fashioned blues, jazz, country and Americana
music. In a time of corporate ownership of broadcast outlets, it is also one of only three Hudson Valley radio stations that are independently owned - the other
two being WTBQ in Warwick and WDST in Woodstock. WHVW broadcasts on 950 kHz with a power of 500 watts daytime and 57 watts nighttime from a tower located off
Route 9G in the Town of Hyde Park. Its studios are located at 316 Main Street in Poughkeepsie, New York.
</item 1>

<item 2>
Tucson, Arizona
Tracks include Tucson Raceway Park and Rillito Downs. Tucson Raceway Park hosts NASCAR-sanctioned auto racing events and is one of only two asphalt short tracks
in Arizona. Rillito Downs is an in-town destination on weekends in January and February each year. This historic track held the first organized quarter horse
races in the world, and they are still racing there. The racetrack is threatened by development. The Moltacqua racetrack, was another historic horse racetrack
located on what is now Sabino Canyon Road and Vactor Ranch Trail, but it no longer exists.
</item 2>

<item 3>
Tucson, Arizona
Tucson (/ˈtuːsɒn/ /tuːˈsɒn/) is a city and the county seat of Pima County, Arizona, United States, and home to the University of Arizona. The 2010 United States
Census put the population at 520,116, while the 2013 estimated population of the entire Tucson metropolitan statistical area (MSA) was 996,544. The Tucson MSA
forms part of the larger Tucson-Nogales combined statistical area (CSA), with a total population of 980,263 as of the 2010 Census. Tucson is the second-largest
populated city in Arizona behind Phoenix, both of which anchor the Arizona Sun Corridor. The city is  located 108 miles (174 km) southeast of Phoenix and 60 mi
(97 km) north of the U.S.-Mexico border. Tucson is the 33rd largest city and the 59th largest metropolitan area in the United States. Roughly 150 Tucson
companies are involved in the design and manufacture of optics and optoelectronics systems, earning Tucson the nickname Optics Valley.
</item 3>

<item 4>
KYSE
KYSE is a Regional Mexican radio station at 94.7 FM in El Paso, Texas, airing the "La Tricolor " format from its owner, Entravision Communications. The station
has been an Alternative Rock station KHRO (Hero 94.7) and Country stations KATM and KSET. Its studio facilities are located on North Mesa Street/Highway 20 in
northwest El Paso, and its transmitter is located atop the Franklin Mountains in the El Paso city limits.
</item 4>

<item 5>
Tucson, Arizona
Tucson is located 118 mi (190 km) southeast of Phoenix and 60 mi (97 km) north of the United States - Mexico border. The 2010 United States Census puts the
city's population at 520,116 with a metropolitan area population at 980,263. In 2009, Tucson ranked as the 32nd largest city and 52nd largest metropolitan area
in the United States. A major city in the Arizona Sun Corridor, Tucson is the largest city in southern Arizona, the second largest in the state after Phoenix.
It is also the largest city in the area of the Gadsden Purchase. As of 2015, The Greater Tucson Metro area has exceeded a population of 1 million.
</item 5>

<item 6>
Helvetia, Arizona
Helvetia is a populated place in Pima County, Arizona, that was settled in 1891 and abandoned in the early 1920s. Helvetia is an ancient name for Switzerland.
</item 6>

<item 7>
Tucson, Arizona
By 1900, 7,531 people lived in the city. The population increased gradually to 13,913 in 1910. At about this time, the U.S. Veterans Administration had begun
construction on the present Veterans Hospital. Many veterans who had been gassed in World War I and were in need of respiratory therapy began coming to Tucson
after the war, due to the clean dry air. Over the following years the city continued to grow, with the population increasing to 20,292 in 1920 and 36,818 in
1940. In 2006 the population of Pima County, in which Tucson is located, passed one million while the City of Tucson's population was 535,000.
</item 7>

<item 8>
Phoenix (German TV station)
Phoenix (stylised as phoenıx) is a German free-to-air television channel which is operated jointly by public-service broadcasters ARD and ZDF. It broadcasts
documentaries, news, special events coverage and discussion programmes. Phoenix's headquarters are in Bonn, the former West German capital.
</item 8>

<item 9>
KRQQ
KRQQ is an FM radio station in Tucson, Arizona, which is licensed to broadcast on the frequency of 93.7 MHz. It has a power of 93,000 watts effective radiated
power and is owned by . Its transmitter is on Tucson Mountain. Known as 93.7 KRQ, the station plays Top 40 (CHR) music, and its primary audience or demographic
is teens and young adults. Its studios are located north of downtown Tucson along Oracle Road.
</item 9>

<item 10>
Tucson, Arizona
The Tucson metro area is served by many local television stations and is the 68th largest designated market area (DMA) in the U.S. with 433,310 homes (0.39% of
the total U.S.). It is limited to the three counties of southeastern Arizona (Pima, Santa Cruz, and Cochise) The major television networks serving Tucson are:
KVOA 4 (NBC), KGUN 9 (ABC), KMSB-TV 11 (Fox), KOLD-TV 13 (CBS), KTTU 18 (My Network TV) and KWBA 58 (The CW). KUAT-TV 6 is a PBS affiliate run by the University
of Arizona (as is sister station KUAS 27).
</item 10>
=== END ITEM id=6d7684b74be8c998 ===
