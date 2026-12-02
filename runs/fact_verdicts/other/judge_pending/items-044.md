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

This file has 3 items.

=== ITEM id=1b3595848169bc4f ===
Gold sentences and facts:
Sentence 0: Dragon Ball Z ( ドラゴンボール ゼット , Doragon Bōru Zetto , commonly abbreviated as DBZ ) is the long - running anime sequel to the Dragon Ball TV series , adapted from the final twenty - six volumes of the Dragon Ball manga written by Akira Toriyama . The manga portion of the series debuted in Weekly Shōnen Jump in October 4 , 1988 and lasted until 1995 ; the anime adaptation premiered in Japan on Fuji Television on April 26 , 1989 , taking over its predecessor 's time slot , and ran until its end on January 31 , 1996 , lasting 291 episodes in Japan , and 276 episodes in the United States originally , although all 291 episodes were later broadcast when content from the first 67 episodes was restored .
  Fact 0.0: Dragon Ball Z (ドラゴンボール ゼット, Doragon Bōru Zetto, commonly abbreviated as DBZ) is the long-running anime sequel to the Dragon Ball TV series.
  Fact 0.1: Dragon Ball Z is adapted from the final twenty-six volumes of the Dragon Ball manga written by Akira Toriyama.
  Fact 0.2: The Dragon Ball Z manga portion debuted in Weekly Shōnen Jump in October 4, 1988.
  Fact 0.3: The Dragon Ball Z manga portion lasted until 1995.
  Fact 0.4: The Dragon Ball Z anime adaptation premiered in Japan on Fuji Television on April 26, 1989.
  Fact 0.5: The Dragon Ball Z anime adaptation took over its predecessor's time slot.
  Fact 0.6: The Dragon Ball Z anime adaptation ended on January 31, 1996.
  Fact 0.7: The Dragon Ball Z anime adaptation lasted 291 episodes in Japan.
  Fact 0.8: The Dragon Ball Z anime adaptation originally lasted 276 episodes in the United States.
  Fact 0.9: All 291 Dragon Ball Z episodes were later broadcast, after content from the first 67 episodes was restored.

Retrieved items:
<item 1>
List of Dragon Ball Z episodes
! We 'll Make a Huge Genki Dama '' / `` Call to Action '' `` Saigo no Kibō ! ! Tsukuru ze Dekkai Genkidama '' ( 最後 の 希望 ! ! 作る ぜ でっかい 元気 玉 ) November 22 , 1995
March 26 , 2003 285 270 `` Ultra-Impressive ! ! The Genki Dama From Everyone is Finished '' / `` People of Earth Unite '' `` Chōkangeki ! ! Dekita ze Minna no
Genkidama '' ( 超 感激 ! ! でき た ぜ みんなの 元気 玉 ) November 29 , 1995 March 27 , 2003 286 271 `` Son Goku is Strongest After All ! ! Majin Boo is Eliminated '' / ``
Spirit Bomb Triumphant '' `` Yappari Saikyō Son Gokū ! !
</item 1>

<item 2>
List of Dragon Ball Z episodes
! Yabō wa Yurusanai '' ( 待っ てろ バビディ ! ! 野望 は 許さ ない ) June 22 , 1994 October 31 , 2001 231 216 `` The Seal is Broken ! Out Comes the Vicious Majin Boo ! ! '' /
`` Magic Ball of Buu '' `` Toketa Fūin ! Deruzo Kyōaku Majin Bū ! ! '' ( 解け た 封印 ! 出る ぞ 凶悪 魔 人 ブウ ! ! ) June 29 , 1994 November 1 , 2001 232 217 `` I Wo n't
Allow the Revival ! ! A Kamehame - Ha of Resistance '' / `` Buu is Hatched ! '' `` Fukkatsu Sasenai ! ! Teikō no Kamehameha '' ( 復活 させない ! !
</item 2>

<item 3>
List of Dragon Ball Z episodes
! Obake de Seikō Bū Taiji ! ? '' ( やっ た ぜ ! ! オバケ で 成功 ブウ 退治 ! ? ) March 8 , 1995 October 22 , 2002 260 245 `` Escape From Another Dimension ! ! Super Gotenks 3
'' / `` Feeding Frenzy '' `` Ijigen kara no Dasshutsu ! ! Sūpā Gotenkusu Surī '' ( 異 次元 から の 脱出 ! ! 超 ゴテンクス 3 ) March 15 , 1995 October 23 , 2002 261 246 ``
Going Too Far ! ? Boo - Boo Volleyball '' / `` Gotenks is Awesome '' `` Norisugi ! ? Bū Bū Barēbōru '' ( ノリ すぎ ! ?
</item 3>

<item 4>
List of Dragon Ball Z episodes
! 悪く て 強く て とんでも ない 奴 ) October 24 , 1990 May 16 , 1998 October 4 , 2005 ( re-dub ) 65 52 / 55 `` Do n't Die , Gohan ! Goku Finally Touches Down on the
Battlefield '' / `` Enter Goku '' ( Let the Battle Begin ) `` Shinu na Gohan ! Gokū , Tsui ni Kessenjō ni Tōchaku Da '' ( 死ぬ な 悟 飯 ! 悟空 、 ついに 決戦 場 に 到着 だ )
October 31 , 1990 May 23 , 1998 October 5 , 2005 ( re-dub ) 66 53 / 56 `` Uncommon Strength ! ! Son Goku , the Legendary Super Saiyan '' / `` Goku ... Super
Saiyan ? '' ( Goku 's New Power ) `` Ketahazure no Tsuyosa ! !
</item 4>

<item 5>
List of Dragon Ball Z episodes
? '' ( 炎 の 決勝 ! ! 悟空 か パイクーハン か ! ? ) August 25 , 1993 September 13 , 2001 199 184 `` Do n't Let Victory Get Away ! ! Finish With an Ultra-Fast Kamehame - Ha ''
/ `` Goku vs. Pikkon '' `` Nigasu na Shōri ! ! Kimero Chōhaya Kamehameha '' ( 逃す な 勝利 ! ! 決めろ 超速 かめ はめ 波 ) September 1 , 1993 September 14 , 2001 200 185 ``
Seven Years Since Then ! Starting Today , I 'm a High School Student '' / `` Gohan Goes to High School '' `` Are kara Shichinen ! Kyō kara Boku wa Kōkōsei '' (
あれ から 7 年 !
</item 5>

<item 6>
List of Dragon Ball Z episodes
! ゴテンクス 吸収 ! ? ) May 24 , 1995 November 4 , 2002 266 251 `` For the Sake of the Entire Universe ... Return to Life , Son Goku '' / `` The Old Kai 's Weapon ''
`` Zen'uchū no Tame ni ... Yomigaere Son Gokū '' ( 全 宇宙 の ため に ... よみがえれ 孫悟空 ) May 31 , 1995 November 5 , 2002 267 252 `` The Miracle Happens Once ... Will the
Super Combination With Gohan Come About ? '' / `` Ready to Fuse ? '' `` Kiseki wa Ichido ... Naru ka Gohan to no Chōgattai '' ( 奇跡 は 一度 ... なる か 悟 飯 と の 超 合体 )
June 7 , 1995 November 6 , 2002 268 253 `` Merged ! !
</item 6>

<item 7>
List of Dragon Ball Z episodes
Season Episodes Japanese airdates English airdates Saiyan Saga 39 ( 1 -- 39 ) April 26 , 1989 -- March 7 , 1990 September 13 , 1996 -- September 20 , 1997 (
edited ) June 14 , 2005 -- August 18 , 2005 ( uncut ) Namek and Captain Ginyu Sagas 35 ( 40 -- 74 ) March 14 , 1990 -- January 16 , 1991 September 20 , 1997 --
April 4 , 1998 ( edited ) September 13 , 1999 -- September 20 , 1999 ( uncut ep. 68 -- 74 ) August 22 , 2005 -- October 10 , 2005 ( uncut ep. 40 -- 67 ) Frieza
Saga 33 ( 75 -- 107 ) January 23 , 1991 -- September 11 , 1991 September 21 , 1999 -- November 3 , 1999 Garlic Jr. , Trunks and Androids Sagas 32 ( 108 -- 139 )
September 18 ,
</item 7>

<item 8>
List of Dragon Ball Z episodes
! 100 倍 超 重力 の 中 の 悟空 ) August 8 , 1990 November 8 , 1997 September 21 , 2005 ( re-dub ) 58 45 `` Freeza 's Secret Weapon ! The Devilish Ginyu Special Corps ''
/ `` Immortality Denied '' ( Unknown Enemies ) `` Furīza no Himitsu Heiki ! Akuma no Ginyū Tokusentai '' ( フリーザ の 秘密 兵器 ! 悪魔 の ギニュー 特 戦隊 ) August 22 , 1990
November 15 , 1997 September 22 , 2005 ( re-dub ) NA 46 `` The Decisive Battle for the Entire Earth '' / `` The Tree of Might : Part 1 '' `` Chikyū Marugoto
Chōkessen '' ( 地球 まるごと 超 決戦 ) NA November 15 ,
</item 8>

<item 9>
List of Dragon Ball Z episodes
! 四 星球 は フリーザ の 手 に ) August 29 , 1990 January 31 , 1998 September 26 , 2005 ( re-dub ) 60 47 / 50 `` Charge ! ! The Kaio - ken and Kamehame - Ha of an
Indomitable Spirit '' / `` Scramble for the Dragon Balls ! '' ( Bulma 's Big Day ) `` Gekitotsu da ! ! Fukutsu no Tōshi no Kaiōken to Kamehameha '' ( 激突 だ ! !
不屈 の 闘志 の 界 王 拳 と カメハメ 波 ) September 5 , 1990 February 7 , 1998 September 27 , 2005 ( re-dub ) 61 48 / 51 `` The Great Battle Approaches ! Ginyu 's Special
Corps Takes the Stage ! ! '' / `` Arrival of the Ginyu Force '' ( Hidden Power ) `` Semaru Chō - Kessen !
</item 9>

<item 10>
Dragon Ball Z, adapted from the final 26 volumes of Akira Toriyama’s manga, aired in Japan from April 1989 to January 1996 for 291 episodes. Its original US
broadcast had 276 edited episodes; all 291 later aired with content restored. Funimation’s nine DVD “seasons” group episodes by story arcs, not original
broadcast seasons. The series covers Saiyan through Kid Buu sagas, used two pairs of Japanese opening and ending themes, and
</item 10>

<item 11>
List of Dragon Ball Z episodes
! ブッ 飛べ ヤコン ) April 13 , 1994 October 18 , 2001 224 209 `` A Great Miscalculation ! ! Satan vs. Three Super-Warriors ! ? '' / `` Battle Supreme '' `` Daigosan !
! Satan tai Sannin no Chōsenshi ! ? '' ( 大 誤算 ! ! サタン VS3 人 の 超 戦士 ! ? ) April 20 , 1994 October 22 , 2001 225 210 `` Such Strong Kids ! ! No. 18 's Close Fight
! ? '' / `` Eighteen Unmasks '' `` Tsuyoi ze Chibikko ! ! Jūhachigō Daikusen ! ? '' ( 強い ぜ チビッコ ! ! 18 号 大 苦戦 ! ? )
</item 11>

<item 12>
List of Dragon Ball Z episodes
( Saiyan Sized Secret ) `` Ima da Gokū ! Subete o Kaketa Saigo no Ōwaza '' ( いまだ 悟空 ! すべて を 賭け た 最後 の 大 技 ) December 20 , 1989 May 3 , 1997 August 4 , 2005 (
re-dub ) 32 24 `` Battle Power Times Ten ! ! Vegeta 's Great Metamorphosis '' / `` Vegeta ... Saiyan Style ! '' ( Spirit Bomb Away ! ) `` Sentōryoku Jūbai ! !
Bejīta Daihenshin '' ( 戦闘 力 10 倍 ! ! ベジータ 大 変身 ) January 17 , 1990 May 10 , 1997 August 8 , 2005 ( re-dub ) 33 25 `` Do n't Die , Father ! ! This is the Depth
of Gohan 's Power '' / `` Stop Vegeta Now ! ''
</item 12>

<item 13>
*Dragon Ball Z*, adapted from manga volumes 17–42, aired in Japan from 1989–1996 for 291 episodes. The original U.S. run edited this to 276 episodes; all 291
later aired restored. Funimation’s nine DVD seasons group story arcs. The series spans the Saiyan through Kid Buu sagas and used two opening/ending theme pairs.
The excerpts catalog episode titles, numbering, and Japanese, U.S., and re-dub dates,
</item 13>

<item 14>
List of Dragon Ball Z episodes
? ブウブウ バレーボール ) March 22 , 1995 October 24 , 2002 262 247 `` Truly ' Great ' ! ! A Reborn Gohan Returns to Earth '' / `` Unlucky Break '' `` Masa ni Gurēto ! !
Shinsei Gohan Chikyū e '' ( まさに グレート ! ! 新生 悟 飯 地球 へ ) April 26 , 1995 October 28 , 2002 263 248 `` Boo Overwhelmed ! ! Gohan 's Miracle Power '' / `` A Whole
New Gohan '' `` Bū o Attō ! ! Gohan no Mirakuru Pawā '' ( ブウ を 圧倒 ! ! 悟 飯 の ミラクル パワー ) May 3 , 1995 October 29 , 2002 264 249 `` Has He Done It ! ? Majin Boo 's
Great Explosion '' / `` Search for Survivors '' `` Yatta ka !
</item 14>

<item 15>
List of Dragon Ball Z episodes
! お め え だけ は オラ が 倒す ) April 17 , 1991 October 6 , 1999 88 73 `` The Two Superpowers Collide ! A Fistfight Where Both Turn Serious ! ! ! '' / `` Clash of the
Super Powers '' `` Gekitotsu no Ni Dai Chō Pawā ! Honki Dōshi no Nikudan Sen ! ! ! '' ( 激突 の 2 大 超 パワー ! 本気 同士 の 肉弾 戦 ! ! ! ) April 24 , 1991 October 7 , 1999
89 74 `` Freeza 's Terrible Declaration ! I Will Defeat You Without Using My Hands '' / `` Frieza 's Boast '' `` Furīza Kyōfu no Sengen ! Te o Tsukawazu Omae o
Taosu '' ( フリーザ 恐怖 の 宣言 !
</item 15>

<item 16>
List of Dragon Ball Z episodes
? ゼット ソード が 折れ ちゃっ た ) December 14 , 1994 October 7 , 2002 251 236 `` Birth of a Superhuman Warrior ! ! His Name is Gotenks '' / `` Gotenks is Born '' `` Gattai
Chōjin Tanjō ! ! Sono Na wa Gotenkusu '' ( 合体 超人 誕生 ! ! その 名 は ゴテンクス ) December 21 , 1994 October 8 , 2002 252 237 `` The Final Weapon is Engaged ! ? Satan Will
Save the Earth '' / `` Unlikely Friendship '' `` Saishū Heiki Shidō ! ? Satan wa Chikyū o Sukuu '' ( 最終 兵器 始動 ! ? サタン は 地球 を 救う ) January 11 , 1995 October 9 ,
2002 253 238 `` I 've Stopped Killing ! !
</item 16>

<item 17>
List of Dragon Ball Z episodes
2007 6 75 -- 107 Frieza Saga Season Four February 19 , 2008 6 108 -- 139 Garlic Jr. / Trunks / Androids Saga Season Five May 27 , 2008 6 140 -- 165 Imperfect
Cell / Perfect Cell Saga Season Six September 16 , 2008 6 166 -- 194 Cell Games Saga Season Seven November 11 , 2008 6 195 -- 219 Great Saiyaman / World
Tournament Saga Season Eight February 10 , 2009 6 220 -- 253 Babidi / Majin Buu Saga Season Nine May 19 , 2009 6 254 -- 291 Fusion / Kid Buu Saga Funimation
Dragon Box Z Sets ( edit ) Name Date Discs Episodes Dragon Box Z , Vol. 1 November 17 , 2009 6 1 -- 42 Dragon Box Z , Vol. 2 February 16 , 2010 6 43 -- 84
Dragon Box Z , Vol. 3 May 4 , 2010 6 85 -- 126 Dragon Box Z , Vol.
</item 17>

<item 18>
List of Dragon Ball Z episodes
Contents ( hide ) 1 Seasons overview 2 Episode list 2.1 Season 1 : Saiyan Saga ( 1989 -- 1990 ) 2.2 Season 2 : Namek and Captain Ginyu Sagas ( 1990 -- 1991 )
2.3 Season 3 : Frieza Saga ( 1991 ) 2.4 Season 4 : Garlic Jr.
</item 18>

<item 19>
List of Dragon Ball Z episodes
The series was broadcast in eight separate near - continuous blocks ( 1 - 35 , 36 - 67 , 68 - 107 , 108 - 116 , 117 - 194 , 195 - 237 , 238 - 276 , and 277 -
291 ) , with breaks varying between four months to over a year between each block . In only one instance ( between episodes 194 and 195 ) was there actually
parity between the DVD release and the actual broadcast sequence in terms of the end of one `` season '' and the beginning of the next .
</item 19>

<item 20>
List of Dragon Ball Z episodes
The manga portion of the series debuted in Weekly Shōnen Jump in October 4 , 1988 and lasted until 1995 ; the anime adaptation premiered in Japan on Fuji
Television on April 26 , 1989 , taking over its predecessor 's time slot , and ran until its end on January 31 , 1996 , lasting 291 episodes in Japan , and 276
episodes in the United States originally , although all 291 episodes were later broadcast when content from the first 67 episodes was restored . Dragon Ball Z
uses four pieces of theme music in the Japanese version . From episodes 1 - 199 , the opening theme is `` Cha - La Head - Cha - La '' by Hironobu Kageyama , and
the closing theme is `` Detekoi Tobikiri Zenkai Pawā ! '' by MANNA . From episodes 200 - 291 , the opening and closing themes are `` We Gotta Power '' and ``
Boku - Tachi wa Tenshi Datta , '' both by Hironobu Kagayama .
</item 20>
=== END ITEM id=1b3595848169bc4f ===

=== ITEM id=99852d9ab93071cb ===
Gold sentences and facts:
Sentence 0: The Raiders had a great chance to score a touchdown early in the game after cornerback Charles Woodson intercepted Buccaneers quarterback Brad Johnson 's pass on the third play of the game and returned it 12 yards to the Tampa Bay 36 - yard line . However , six plays later , Tampa Bay defensive end Simeon Rice sacked Raiders quarterback Rich Gannon on third down , forcing Oakland to settle for kicker Sebastian Janikowski 's 40 - yard field goal to give them a 3 -- 0 lead .
  Fact 0.0: Cornerback Charles Woodson intercepted a pass thrown by Buccaneers quarterback Brad Johnson.
  Fact 0.1: The interception happened on the third play of the game.
  Fact 0.2: Charles Woodson returned the interception 12 yards to the Tampa Bay 36-yard line.
  Fact 0.3: The Raiders had a great chance to score a touchdown early in the game after the interception.
  Fact 0.4: Six plays after the interception, Tampa Bay defensive end Simeon Rice sacked Raiders quarterback Rich Gannon on third down.
  Fact 0.5: The sack forced Oakland to settle for a field goal.
  Fact 0.6: Kicker Sebastian Janikowski kicked a 40-yard field goal for Oakland.
  Fact 0.7: The field goal gave Oakland a 3-0 lead.
Sentence 1: Still , even Gruden had trouble getting the offense in sync during his first year as Tampa Bay 's head coach . In 2002 , the Buccaneers ranked 25th in the league in total yards gained ( 5,222 ) . Quarterback Brad Johnson made the Pro Bowl , completing 281 out of 451 passes for 3,049 yards , 22 touchdowns , and only 6 interceptions . Running back Michael Pittman led the team in rushing with 718 yards and one touchdown , and caught 59 passes for 477 yards . Pro Bowl fullback Mike Alstott had 548 rushing yards and 5 touchdowns , and also had 35 receptions for 242 yards and 2 touchdowns . Wide receiver Keyshawn Johnson led the team with 76 receptions for 1,088 yards and 5 touchdowns , while wide receiver Keenan McCardell had 61 receptions for 670 yards and 6 touchdowns .
  Fact 1.0: Even Gruden had trouble getting the offense in sync during his first year as Tampa Bay's head coach.
  Fact 1.1: In 2002, the Buccaneers ranked 25th in the league in total yards gained.
  Fact 1.2: The Buccaneers gained 5,222 total yards in 2002.
  Fact 1.3: Quarterback Brad Johnson made the Pro Bowl.
  Fact 1.4: Brad Johnson completed 281 of 451 passes for 3,049 yards.
  Fact 1.5: Brad Johnson threw 22 touchdowns.
  Fact 1.6: Brad Johnson threw only 6 interceptions.
  Fact 1.7: Running back Michael Pittman led the Buccaneers in rushing with 718 yards and one touchdown.
  Fact 1.8: Michael Pittman caught 59 passes for 477 yards.
  Fact 1.9: Pro Bowl fullback Mike Alstott had 548 rushing yards and 5 touchdowns.
  Fact 1.10: Mike Alstott had 35 receptions for 242 yards and 2 touchdowns.
  Fact 1.11: Wide receiver Keyshawn Johnson led the team with 76 receptions for 1,088 yards and 5 touchdowns.
  Fact 1.12: Wide receiver Keenan McCardell had 61 receptions for 670 yards and 6 touchdowns.

Retrieved items:
<item 1>
Super Bowl XXXVII
43 Zack Crockett 6 0 3.00 Rich Gannon 0 1.00 Raiders Receiving Rec Yds TD LG Target Charlie Garner 7 51 0 9 11 Jerry Rice 5 77 48t 8 Doug Jolley 5 59 0 25 7
Jerry Porter 62 39t 9 Tim Brown 9 0 9 Jon Ritchie 7 0 7 Tyrone Wheatley 7 0 7 Marcus Knight 0 0 0 0 Buccaneers Passing C / ATT Yds TD INT Rating Brad Johnson 18
/ 34 215 79.9 Buccaneers Rushing Car Yds TD LG Yds / Car Michael Pittman 29 124 0 24 4.28 Mike Alstott 10 15 5 1.50 Brad Johnson 10 0 10 10.00 Aaron Stecker 0
1.00 Tom Tupa 0 0 0 0.00 Buccaneers Receiving Rec Yds TD LG Target Keyshawn Johnson 6 69 0 18 11 Mike Alstott 5 43 0 16 8 Joe
</item 1>

<item 2>
Super Bowl XXXVII
January 15 , 2003 . Retrieved August 27 , 2012 . Jump up ^ Mitchell , Fred ( January 27 , 2003 ) . `` In their fashion , Bucs fans laugh '' . Chicago Tribune .
Retrieved August 27 , 2012 . Jump up ^ Vivinetto , Gina ( January 27 , 2003 ) . `` Super Bowl XXXVII : Superstars belt out favorites , or lip synch them '' .
St. Petersburg Times . ^ Jump up to : George , Thomas ( January 27 , 2003 ) . `` Bucs steal the treasure '' . The New York Times . Retrieved August 27 , 2012 .
^ Jump up to : `` Tampa Bay Buccaneers 48 vs. Oakland Raiders 21 '' . pro-football - reference . Retrieved August 27 , 2012 . Jump up ^ Cunningham , Michael ;
Skolnick , Ethan J. ( January 27 , 2003 ) . `` Treu Gets The Call In Robbins ' Absence '' . South Florida Sun - Sentinel .
</item 2>

<item 3>
Super Bowl XXXVII
Then on third and 18 from the Oakland 29 - yard line , Tampa Bay linebacker Derrick Brooks intercepted a pass from Gannon and returned it 44 yards for a
touchdown , giving the Buccaneers a 41 -- 21 lead with only 1 : 18 left , and leading Buccaneers radio announcer Gene Deckerhoff to make his famous call of ``
The dagger 's in , we 're gon na win the Super Bowl ! '' . A few plays later , with the Raiders now playing for pride , Dwight Smith intercepted a tipped pass
and returned it 50 yards for a touchdown with only two seconds remaining . Gramatica kicked the extra point , and the Buccaneers were up 48 -- 21 . Raiders
defensive tackle Chris Cooper returned Gramatica 's kickoff 6 yards before being tackled by Jack Golden , ending the game . The Buccaneers won their first -
ever Super Bowl with a 48 - 21 victory . Gannon said after the game that his performance was `` nightmarish '' .
</item 3>

<item 4>
Super Bowl XXXVII
Phillips 25 Brian Kelly 26 Dwight Smith 27 Aaron Stecker 30 Darian Barnes 31 Tim Wansley 32 Michael Pittman 34 Dexter Jackson ( MVP ) 35 Corey Ivy 36 Travis
Stephens 38 John Howell 40 Mike Alstott 41 Daniel Wilcox 43 Jameel Cook 45 Mike Solwold 47 John Lynch 51 Alshermond Singleton 52 Nate Webster 53 Shelton Quarles
54 Idris Price 55 Derrick Brooks 56 Ryan Nece 58 Jack Golden 59 Justin Smith 60 Cosey Coleman 62 Jeff Christy 64 Dan Goodspeed 65 Russ Hochstein 66 Ryan
Benjamin 67 Kenyatta Walker 68 Morris Unutoa 71 Kerry Jenkins 72 Roman Oben 74 Cornell Green 75 Lomas Brown 77 Todd Washington 80 Todd Yoder 81 Charles Lee 81
Marco Battaglia 83 Joe Jurevicius 84 Reggie Barlow 85 Ken Dilger 86 Karl Williams 87 Keenan McCardell 88 Rickey Dudley 89 Casey Crawford 90 Buck Gurley 91 Chuck
Darby 92 Anthony McFarland 93 DeVone Claybrooks
</item 4>

<item 5>
Super Bowl XXXVII
This was the last Super Bowl until Super Bowl 50 to take place in California . It was the first and only time until Super Bowl XLVIII in Super Bowl history that
the league 's number one - ranked offense ( Raiders ) was pitted against the league 's number one - ranked defense ( Buccaneers ) . Super Bowl XXXVII is also
referred to as the `` Pirate Bowl '' , due to both teams ' pirate - themed names . The game is sometimes referred to as the `` Gruden Bowl '' , because the
primary storyline surrounding the game revolved around Jon Gruden . Gruden was the Raiders ' head coach from 1998 to 2001 , and then became the Buccaneers coach
in 2002 . Tampa Bay , `` Gruden 's new team '' , made their first Super Bowl appearance in team history after posting a 12 -- 4 regular season record . Oakland
, `` Gruden 's old team '' , advanced to their fifth Super Bowl after an 11 -- 5 regular season . This was also the first Super Bowl to feature two former
division rivals , as the Buccaneers and Raiders both played in the AFC West in 1976 .
</item 5>

<item 6>
Super Bowl XXXIX
2020 ) LV ( 2021 ) LVI ( 2022 ) LVII ( 2023 ) People Champions Pre-Super Bowl NFL champions Head coaches Active head coach history Quarterbacks Officials Awards
, trophies , records Super Bowl ring Vince Lombardi Trophy Most Valuable Players Records Broadcast and production National anthem Halftime Commercials USA Today
Ad Meter Adbowl List Broadcast Network broadcasters Counterprogramming Lead - out programming Television ratings Super Bowl Sunday Curse New England Patriots
Super Bowl XXXIX champions 4 Adam Vinatieri 6 Rohan Davey 8 Josh Miller 10 Kevin Kasper 12 Tom Brady 13 Jim Miller 14 P.K. Sam 18 Cedric James 19 Ricky Bryant
21 Randall Gay 22 Asante Samuel 23 Omare Lowe 24 Ty Law 26 Eugene Wilson 27 Rabih Abdullah 28 Corey Dillon 29 Earthwind Moreland 30 Je'Rod Cherry 31 Hank Poteat
32 Kory Chapman 33 Kevin Faulk 34 Cedric Cobbs 35 Patrick Pass 37 Rodney Harrison 38 Tyrone Poole 39 Guss Scott 42 Dexter Reid 46 Zeron Flemister 47 Justin
Kurpeikis 48 Tully
</item 6>

<item 7>
Super Bowl XXXVII
18 11 Mike Alstott 5 43 0 16 8 Joe Jurevicius 78 0 33 Keenan McCardell 13 8t Ken Dilger 12 0 12 Rickey Dudley 0 0 0 0 Completions / attempts Carries Long gain
Receptions Times targeted Starting lineups ( edit ) Source : Hall of Fame ‡ Oakland Position Position Tampa Bay Offense Tim Brown ‡ WR Keyshawn Johnson Barry
Sims LT Roman Oben Frank Middleton LG Kerry Jenkins Adam Treu Jeff Christy Mo Collins RG Cosey Coleman Lincoln Kennedy RT Kenyatta Walker Doug Jolley TE Ken
Dilger Jerry Rice ‡ WR Keenan McCardell Rich Gannon QB Brad Johnson Jerry Porter WR FB Mike Alstott Charlie Garner RB Michael Pittman Defense DeLawrence Grant
DE LE Greg Spires Sam Adams DT Warren Sapp ‡ John Parrella DT NT Chuck Darby Regan Upshaw DE RE Simeon Rice Bill Romanowski LLB SLB Dwight Smith Napoleon Harris
MLB Shelton Quarles Eric Barton RLB WLB Derrick Brooks ‡ Charles Woodson LCB Brian Kelly Tory James RCB Ronde Barber Anthony Dorsett
</item 7>

<item 8>
Super Bowl XXXVII
Super Bowl XXXVII - wikipedia Super Bowl XXXVII Jump to : navigation , search Super Bowl XXXVII Oakland Raiders ( AFC ) Tampa Bay Buccaneers ( NFC ) 21 48 Total
OAK 0 6 12 21 TB 17 14 14 48 Date January 26 , 2003 ( 2003 - 01 - 26 ) Stadium Qualcomm Stadium , San Diego , California MVP Dexter Jackson , Safety Favorite
Raiders by 4 Referee Bill Carollo Attendance 67,603 Future Hall of Famers Buccaneers : Derrick Brooks , Warren Sapp Raiders : Al Davis ( owner / general manager
) , Tim Brown , Jerry Rice , Rod Woodson Ceremonies National anthem Dixie Chicks Coin toss 1972 Miami Dolphins : Don Shula , Bob Griese , Larry Csonka , Larry
Little , Jim Langer , Nick Buoniconti , Paul Warfield Halftime show Shania Twain , No Doubt , and Sting TV in the United States Network ABC Announcers Al
Michaels , John Madden , Melissa Stark and Lynn Swann Nielsen ratings 40.7 ( est .
</item 8>

<item 9>
Super Bowl XXXVII
Quarterback Brad Johnson made the Pro Bowl , completing 281 out of 451 passes for 3,049 yards , 22 touchdowns , and only 6 interceptions . Running back Michael
Pittman led the team in rushing with 718 yards and one touchdown , and caught 59 passes for 477 yards . Pro Bowl fullback Mike Alstott had 548 rushing yards and
5 touchdowns , and also had 35 receptions for 242 yards and 2 touchdowns . Wide receiver Keyshawn Johnson led the team with 76 receptions for 1,088 yards and 5
touchdowns , while wide receiver Keenan McCardell had 61 receptions for 670 yards and 6 touchdowns . However , the Buccaneers ' defense was still the strength
of the team , leading the NFL in total defense ( 252.8 yards per game ) , pass defense ( 155.6 yards per game ) , points allowed ( 12.3 points per game ) ,
passing touchdowns allowed ( 10 ) , interceptions ( 31 ) , and opponent passer rating ( 48.4 ) . Brooks , Lynch , Sapp , and defensive end Simeon Rice all had
Pro Bowl years .
</item 9>

<item 10>
Super Bowl XXXVII
Defensive back Tory James was also a big contributor with 4 interceptions . Playoffs ( edit ) Further information : 2002 -- 03 NFL playoffs The second - seeded
Buccaneers defeated the fourth - seeded San Francisco 49ers , 31 -- 6 , and the top - seeded Philadelphia Eagles on the road , 27 -- 10 , in the playoffs , to
make the Super Bowl for the first time in franchise history . Meanwhile , the top - seeded Raiders were victorious against the fourth - seeded New York Jets ,
30 -- 10 , and the second - seeded Tennessee Titans , 41 -- 24 . The Raiders won against the Titans through Gannon 's pass - oriented offense . Super Bowl
pre-game News ( edit ) The Raiders entered the game favored to win in their first Super Bowl in 19 years . They were also the first franchise to appear in the
Super Bowl in four different decades ( 1960s , 1970s , 1980s , 2000s ; the 1990s was the only decade that they did n't appear in the Super Bowl ) . However ,
much of the media hype surrounded the Gruden trade prior to the season .
</item 10>

<item 11>
Super Bowl XXXVII
Better still for the Buccaneers was that Oakland had n't changed their audible - calling signals that Gruden himself had installed , thus tipping off plays
repeatedly . Johnson finished the game with 18 out of 34 completions for 215 yards and 2 touchdowns , with 1 interception , along with 10 rushing yards .
Pittman was the top rusher of the game with 129 yards . Alstott was the game 's second leading rusher with 15 yards and a touchdown , and had 5 receptions for
43 yards . Wide receiver Keyshawn Johnson was the Buccaneers ' leading receiver with 6 catches for 69 yards . Smith recorded 2 interceptions , 94 return yards ,
and 2 touchdowns . He also added another 23 yards on a kickoff return . Gannon finished the game 24 out of 44 for 272 yards and 2 touchdowns , but was
intercepted a Super Bowl record 5 times . Garner was their leading rusher , but with only 10 yards , and caught 7 passes for 51 yards . Rice was the Raiders '
leading receiver of the game with 5 catches for 77 yards and a touchdown .
</item 11>

<item 12>
Super Bowl XXXVII
Tampa Bay responded by moving the ball to the Oakland 9 - yard line on their ensuing drive , featuring a 24 - yard run by Pittman , but they came up empty after
Tupa fumbled the snap on a field goal attempt . A few plays later , Gannon threw a 48 - yard touchdown pass to wide receiver Jerry Rice with 6 : 06 left in the
game , cutting the Raiders deficit to 34 -- 21 . The two - point conversion failed when Jerry Porter caught the ball but landed out of bounds . Though there was
contact with a defender , the officials deemed the contact incidental rather than a force - out , and therefore that part of the play was non-reviewable . In an
attempt to prevent a Raiders comeback , the Buccaneers managed to run the clock down to 2 : 44 on their ensuing drive before being forced to punt .
</item 12>

<item 13>
Super Bowl XXXVII
Gurley 91 Chuck Darby 92 Anthony McFarland 93 DeVone Claybrooks 94 Greg Spires 95 Ron Warner 96 Ellis Wyms 97 Simeon Rice 98 Corey Smith 99 Warren Sapp -- Onome
Ojo -- T.T. Toliver Head coach : Jon Gruden Coaches : Joe Barry Jeremy Bates Richard Bisaccia Michael Christianson Jay Gruden Monte Kiffin Richard Mann Rod
Marinelli Raheem Morris Bill Muir Johnny Parker Stan Parrish Mike Tomlin Art Valero Kirby Wilson Tampa Bay Buccaneers Founded in 1976 Based and headquartered in
Tampa , Florida Franchise Franchise Seasons History Coaches Players Expansion draft First - round draft picks Draft history Starting quarterbacks Broadcasters
Stadiums Tampa Stadium Raymond James Stadium Culture and lore Hugh Culverhouse Malcolm Glazer Tampa 2 Captain Fear Cheerleaders Snow Bowl A Triumph of the Heart
: The Ricky Bell Story Rivalries Carolina Panthers New Orleans Saints Miami Dolphins Playoff appearances ( 10 ) 1979 1981 1982 1997 1999 2000 2001 2002 2005
2007 Division championships ( 6 ) 1979 1981 1999
</item 13>

<item 14>
Super Bowl XXXVII
However , on third down , Buccaneers safety Dexter Jackson intercepted Gannon 's pass at the 40 - yard line and returned it 9 - yards to near midfield . Then
nine plays after the turnover , Gramatica kicked his second field goal from 43 yards to give Tampa Bay a 6 -- 3 lead . Jackson intercepted another pass on the
Raiders ' next drive and returned it 25 yards to Oakland 's 45 - yard line , making Jackson the first player ever to record two interceptions in the first half
of the Super Bowl . However , the Buccaneers were unable to take advantage of the turnover and were forced to punt . Fortunately for Tampa Bay , they got a big
assist from their punter Tom Tupa , who managed to pin Oakland all the way back at their own 11 - yard line with his punt . The Raiders could not move the ball
either , losing 1 yard on 3 plays with their ensuing drive . Tampa Bay punt returner Karl Williams then returned Shane Lechler 's punt 25 yards , giving the
Buccaneers great field position at Oakland 's 27 - yard line .
</item 14>

<item 15>
Super Bowl XXXVII
Gruden is `` traded '' to the Buccaneers ( edit ) Further information : 2002 Tampa Bay Buccaneers season Raiders owner Al Davis was known to have the lowest
salaries for coaches in the league , and Gruden was no exception . Instead of paying a high salary for Gruden , Davis opted to trade the rights for Gruden to
the Buccaneers in exchange for four draft picks , in a deal similar to what Patriots owner Robert Kraft made with the New York Jets to get head coach Bill
Belichick in 2000 . The Buccaneers ended up giving two first - round picks , two second - round picks and $8 million to the Raiders to get Gruden . Tampa Bay
was desperate to have someone rebuild their offense so it would complement their powerful defense in an attempt to win the Super Bowl . For most of their
history , the Buccaneers were regarded as losers , making the playoffs only three times in their first 20 seasons . But that changed when the team hired Tony
Dungy as head coach in 1996 .
</item 15>

<item 16>
Super Bowl XXXVII
) XLII ( 2008 ) XLIII ( 2009 ) 2010s XLIV ( 2010 ) XLV ( 2011 ) XLVI ( 2012 ) XLVII ( 2013 ) XLVIII ( 2014 ) XLIX ( 2015 ) 50 ( 2016 ) LI ( 2017 ) LII ( 2018 )
LIII ( 2019 ) 2020s LIV ( 2020 ) LV ( 2021 ) LVI ( 2022 ) People Champions Pre-Super Bowl NFL champions Head coaches Active head coach history Quarterbacks
Officials Awards , trophies , records Super Bowl ring Vince Lombardi Trophy Most Valuable Players Records Broadcast and production National anthem Halftime
Commercials USA Today Ad Meter Adbowl List Broadcast Network broadcasters Counterprogramming Lead - out programming Television ratings Super Bowl Sunday Curse
Tampa Bay Buccaneers Super Bowl XXXVII champions 7 Martín Gramática 9 Tom Tupa 10 Shaun King 11 Rob Johnson 14 Brad Johnson 19 Keyshawn Johnson 20 Ronde Barber
23 Jermaine Phillips 25 Brian Kelly 26 Dwight Smith 27 Aaron Stecker 30 Darian Barnes
</item 16>

<item 17>
Super Bowl XXXVII
Aided with Pittman 's gains of 6 and 19 yards , the Buccaneers scored their first touchdown on a 2 - yard run from fullback Mike Alstott , increasing their lead
to 13 -- 3 . Then with 3 : 45 left in the half , Tampa Bay drove 77 yards , assisted by a pair of catches by Alstott for 28 total yards . Johnson finished the
drive with a 5 - yard touchdown pass to wide receiver Keenan McCardell to give the Buccaneers a 20 -- 3 halftime lead . Third quarter ( edit ) Tampa Bay
continued to dominate the game for most of the third quarter . The Buccaneers forced the Raiders to punt on the opening drive of the second half . Next , Tampa
Bay marched 89 yards on a 14 - play drive that took 7 : 52 off the clock , and ended with Johnson 's 8 - yard touchdown pass to McCardell to increase their lead
to 27 -- 3 .
</item 17>

<item 18>
Super Bowl XXXVII
Gannon said after the game that his performance was `` nightmarish '' . Box score ( edit ) Super Bowl XXXVII : Tampa Bay Buccaneers 48 , Oakland Raiders 21
Total Raiders ( AFC ) 0 6 12 21 Buccaneers ( NFC ) 17 14 14 48 at Qualcomm Stadium , San Diego , California Date : January 26 , 2003 Game time : 3 : 26 p.m. PST
Game weather : 81 ° F ( 27 ° C ) , sunny Super Bowl XXXVII Box Score ( hide ) Scoring summary Quarter Time Drive Team Scoring information Score Plays Yards TOP
OAK TB 10 : 40 7 14 2 : 55 OAK 40 - yard field goal by Sebastian Janikowski 0 7 : 51 9 58 2 : 49 TB 31 - yard field goal by Martín Gramática 11 : 16 9 26 3 : 53
TB 43 - yard field goal by Martín Gramática 6 6 : 24 27 2 : 02 TB Mike Alstott 2 - yard touchdown run ,
</item 18>

<item 19>
Super Bowl XXXVII
The Raiders came into the game as four - point favorites . However , the Tampa Bay defense dominated the contest . Oakland quarterback Rich Gannon threw a Super
Bowl record five interceptions , three of which were returned for touchdowns . The Buccaneers also sacked Gannon five times , and scored 34 consecutive points
to build a 34 -- 3 lead late in the third quarter . Tampa Bay safety Dexter Jackson , who had two of those interceptions and returned them for 34 yards , was
named Super Bowl MVP. Jackson became only the second safety and third defensive back named Super Bowl MVP .
</item 19>

<item 20>
Super Bowl XXXVII
But that changed when the team hired Tony Dungy as head coach in 1996 . Dungy , along with his defensive coordinator Monte Kiffin , rebuilt the defense around a
core group of players , such as defensive lineman Warren Sapp , linebacker Derrick Brooks , and defensive backs Ronde Barber and John Lynch . By 1997 , Tampa
Bay ranked 3rd in the league in total yards allowed , 2nd in 1998 , and 3rd in 2000 . With one of the best defenses in the league , Dungy helped guide the
Buccaneers to four playoff appearances in his six years as the team 's head coach . But the team always had one of the worst offenses in the league , and this
was a major factor in their playoff losses . Thus , Dungy was fired and replaced by Gruden . Still , even Gruden had trouble getting the offense in sync during
his first year as Tampa Bay 's head coach . In 2002 , the Buccaneers ranked 25th in the league in total yards gained ( 5,222 ) .
</item 20>
=== END ITEM id=99852d9ab93071cb ===

=== ITEM id=ed82f43c63255c3c ===
Gold sentences and facts:
Sentence 0: The culture of Australia is a Western culture , derived primarily from Britain but also influenced by the unique geography of Australia , the diverse input of Aboriginal , Torres Strait Islander and other Australian people . The British colonization of Australia began in 1788 , and waves of multi-ethnic migration followed . Evidence of a significant Anglo - Celtic heritage includes the predominance of the English language , the existence of a democratic system of government drawing upon the British traditions of Westminster Government , Parliamentarianism and constitutional monarchy , American constitutionalist and federalist traditions , Christianity as the dominant religion , and the popularity of sports originating in ( or influenced by ) the British Isles . Australian culture has diverged significantly since British settlement .
  Fact 0.0: The culture of Australia is a Western culture.
  Fact 0.1: The culture of Australia is derived primarily from Britain.
  Fact 0.2: The culture of Australia is also influenced by the unique geography of Australia.
  Fact 0.3: The culture of Australia is influenced by the diverse input of Aboriginal, Torres Strait Islander and other Australian people.
  Fact 0.4: British colonization of Australia began in 1788.
  Fact 0.5: Waves of multi-ethnic migration followed the British colonization of Australia.
  Fact 0.6: Evidence of a significant Anglo-Celtic heritage in Australia includes the predominance of the English language.
  Fact 0.7: Evidence of Anglo-Celtic heritage in Australia includes a democratic system of government drawing upon the British traditions of Westminster Government, Parliamentarianism and constitutional monarchy.
  Fact 0.8: Evidence of Anglo-Celtic heritage in Australia includes American constitutionalist and federalist traditions.
  Fact 0.9: Evidence of Anglo-Celtic heritage in Australia includes Christianity as the dominant religion.
  Fact 0.10: Evidence of Anglo-Celtic heritage in Australia includes the popularity of sports originating in (or influenced by) the British Isles.
  Fact 0.11: Australian culture has diverged significantly since British settlement.

Retrieved items:
<item 1>
Culture of Australia
The British colonization of Australia began in 1788 , and waves of multi-ethnic migration followed . Evidence of a significant Anglo - Celtic heritage includes
the predominance of the English language , the existence of a democratic system of government drawing upon the British traditions of Westminster Government ,
Parliamentarianism and constitutional monarchy , American constitutionalist and federalist traditions , Christianity as the dominant religion , and the
popularity of sports originating in ( or influenced by ) the British Isles . Australian culture has diverged significantly since British settlement . Aboriginal
people are believed to have arrived as early as 60,000 years ago , and evidence of Aboriginal art in Australia dates back at least 30,000 years . Several states
and territories had their origins as penal colonies , with the first British convicts arriving at Sydney Cove in 1788 . Stories of outlaws like the bushranger
Ned Kelly have endured in Australian music , cinema and literature . The Australian gold rushes from the 1850s brought wealth as well as new social tensions to
Australia , including the miners ' Eureka Stockade rebellion . The colonies established elected parliaments and rights for workers and women before most other
Western nations .
</item 1>

<item 2>
Culture of Australia
The colonies established elected parliaments and rights for workers and women before most other Western nations . Federation in 1901 evidenced a growing sense
of national identity that had developed over the latter half of the 19th century , as seen in the works of the Heidelberg School painters and writers like Banjo
Paterson , Henry Lawson and Dorothea Mackellar . The World Wars profoundly altered Australia 's sense of identity , with World War I introducing the ANZAC
legend , and World War II seeing a reorientation from Britain to the United States as the nation 's foremost major ally . After the second war , 6.5 million
migrants from 200 nations brought immense new diversity , and Australians grew increasingly aware of their proximity to Asia . Over time , the diverse food ,
lifestyle and cultural practices of immigrants have been absorbed into mainstream Australian culture . Contents ( hide ) 1 Development of Australian culture 2
Symbols 3 Language 4 Humour 5 Arts 5.1 Literature 5.2 Theatre 5.3 Architecture 5.4 Visual arts 5.5 Cinema 5.6 Music 5.6. 1 Indigenous music 5.6.
</item 2>

<item 3>
Culture of Australia
Even the most successful and beautiful Australians are eager to proclaim how ordinary they are , to the extent that two - thirds of the highest earning
households define themselves as middle class , lower middle class or even working class . This egalitarian social system makes Australian society appear `` laid
- back '' or relaxed to visitors . Most forms of address are by first name or nickname , and only children regularly use titles such as `` Sir '' or `` Ma'am ''
for authority figures . The mateship culture combined with the original convict and then colonial culture has created an irreverence for established authority ,
particularly if it is pompous or out of touch with reality . Politicians , or `` pollies '' , are generally disliked and distrusted . Politicians who seek to
lead must comply to the views of the egalitarian electorate , who will punish any hint of arrogance or glory - seeking behaviour . Voter turnout at elections
had in fact been so low that compulsory voting was introduced for the 1925 federal election . Mirroring the tall poppy syndrome which brings back to Earth the
high fliers , the egalitarian Australian society has a traditional Australian support for the `` underdog . ''
</item 3>

<item 4>
Culture of Australia
A 1967 referendum to include all Aborigines in the national electoral roll census was overwhelmingly approved by voters . In 1984 , a group of Pintupi people
who were living a traditional hunter - gatherer desert - dwelling life were tracked down in the Gibson Desert and brought into a settlement . They are believed
to have been the last uncontacted tribe . While the British cultural influence remained strong into the 21st century , other influences became increasingly
important . The Hawaiian sport of surfing was adopted in Australia where a beach culture and the locally developed surf lifesaving movement was already
burgeoning in the early 20th century . American pop culture and cinema were embraced in the 20th century , with country music and later rock and roll sweeping
Australia , aided by the new technology of television and a host of American content . The 1956 Melbourne Olympics announced a confident , prosperous post-war
nation , and new cultural icons like Australian country music star Slim Dusty and dadaist Barry Humphries expressed a uniquely Australian identity . Australia
's contemporary immigration program has two components : a program for skilled and family migrants and a humanitarian program for refugees and asylum seekers .
</item 4>

<item 5>
Culture of Australia
In the mid 20th century , as pressure built to express a uniquely Australian identity in music , composers such as John Antill and Peter Sculthorpe drew
influence from nature and Aboriginal culture , and Richard Meale turned to south - east Asian music . Nigel Butterley combined his penchant for international
modernism with an own individual voice . By the beginning of the 1960s , Australian classical music erupted with influences , with composers incorporating
disparate elements into their work , ranging from Aboriginal and south - east Asian music and instruments , to American jazz and blues , to the belated
discovery of European atonality and the avant - garde . Composers like Don Banks , Don Kay , Malcolm Williamson and Colin Brumby epitomise this period . In
recent times composers including Liza Lim , Nigel Westlake , Ross Edwards , Graeme Koehne , Julian Cochran , Georges Lentz , Elena Kats - Chernin , Richard
Mills , Brett Dean and Carl Vine have embodied the pinnacle of established Australian composers .
</item 5>

<item 6>
Culture of Australia
Rolf Harris helped defined a comic tradition in Australian music . Cynical satire has had enduring popularity , with television series such as Frontline ,
targeting the inner workings of `` news and current affairs '' TV journalism , The Hollowmen ( 2008 ) , set in the office of the Prime Minister 's political
advisory ( spin ) department , and The Chaser 's War on Everything , which cynically examines domestic and international politics . Actor / writer Chris Lilley
has produced a series of award - winning `` mockumentary '' style television series about Australian characters since 2005 . The annual Melbourne International
Comedy Festival is one of the largest comedy festivals in the world , and a popular fixture on the city 's cultural calendar . Arts ( edit ) The arts in
Australia -- film , music , painting , theatre , dance and crafts -- have achieved international recognition . While much of Australia 's cultural output has
traditionally tended to fit with general trends and styles in Western arts , the arts as practiced by indigenous Australians represent a unique Australian
cultural tradition , and Australia 's landscape and history have contributed to some unique variations in the styles inherited by Australia 's various migrant
communities .
</item 6>

<item 7>
Culture of Australia
This process intensified from the 1970s onwards . According to Paul James , `` this consciously created interlock of the image of the multinational corporation
with aspects of Australia 's national mythology , has itself over the last decade ( the 1970s to 1980s ) contributed to the maintenance and evolution of those
national themes . But paradoxically , during the same period it has reinforced Australia 's international orientation . '' Symbols ( edit ) Main articles :
National symbols of Australia and Australian royal symbols Golden Wattle , Australia 's floral emblem and the source of Australia 's national colours , green
and gold When the Australian colonies federated on 1 January 1901 , an official competition for a design for an Australian flag was held . The design that was
adopted contains the Union Flag in the left corner , symbolising Australia 's historical links to the United Kingdom , the stars of the Southern Cross on the
right half of the flag indicating Australia 's geographical location , and the seven - pointed Federation Star in the bottom left representing the six states
and the territories of Australia . Other official flags include the Australian Aboriginal Flag , the Torres Strait Islander Flag and the flags of the individual
states and territories .
</item 7>

<item 8>
Culture of Australia
By 2010 , the post-war immigration program had received more than 6.5 million migrants from every continent . The population tripled in the six decades to
around 21 million in 2010 , including people originating from 200 countries . More than 43 per cent of Australians were either born overseas or have one parent
who was born overseas . The population is highly urbanised , with more than 75 % of Australians living in urban centres , largely along the coast . Contemporary
Australia is a pluralistic society , rooted in liberal democratic traditions and espousing informality and egalitarianism as key societal values . While
strongly influenced by Anglo - Celtic origins , the culture of Australia has also been shaped by multi-ethnic migration which has influenced all aspects of
Australian life , including business , the arts , cuisine , sense of humour and sporting tastes . Contemporary Australia is also a culture that is profoundly
influenced by global movements of meaning and communication , including advertising culture . In turn , globalizing corporations from Holden to Exxon have
attempted to associate their brand with Australian cultural identity . This process intensified from the 1970s onwards .
</item 8>

<item 9>
Culture of Australia
Multicultural immigration has increased Australia 's religious diversity . The proportion of the total population who are Christian fell from 71 % in 1996 to
around 61.1 % in 2011 , while people affiliated with non-Christian religions increased from around 3.5 % to 7.2 % over the same period . Buddhism increased most
rapidly from 1.1 % to 2.5 % . Increased immigration from South - East Asia has been a major factor in this growth , but Australians of Anglo - Celtic origin
have also shown increasing interest in Buddhism . Islam increased during the period from 1.1 % to 2.2 % with diverse communities concentrated mainly in Sydney
and Melbourne . The history of the Jews in Australia dates back to the First Fleet , which brought Jewish convicts to Sydney in 1788 . Today , many Jews in
Australia originated as refugees and Holocaust survivors who arrived during and after World War II . Hindus came to Australia as labourers and merchants during
the 19th century and numbers increased dramatically from the 1960s , more than doubling between 1996 and 2006 .
</item 9>

<item 10>
Culture of Australia
Most Aboriginal Australians have a belief system based on the Dreaming , or Dreamtime , which refers both to a time when ancestral spirits created land and
culture , and to the knowledge and practices that define individual and community responsibilities and identity . Conflict and reconciliation between indigenous
and non-indigenous Australians has been a source of much art and literature in Australia , and ancient Aboriginal artistic styles and iconic inventions such as
the boomerang , the didgeridoo and Indigenous Australian music have become symbols of modern Australia . Governor Arthur Phillip hoists the British flag over
the new colony at Sydney in 1788 South Australian suffragette Catherine Helen Spence ( 1825 -- 1910 ) . The Australian colonies established democratic
parliaments from the 1850s and began to grant women the vote in the 1890s . The arrival of the first British settlers at what is now Sydney in 1788 introduced
Western civilisation to the Australian continent .
</item 10>

<item 11>
Culture of Australia
The Legend of The Wild One ) . In The One Day of the Year , Alan Seymour studied the paradoxical nature of the ANZAC Day commemoration by Australians of the
defeat of the Battle of Gallipoli . Ngapartji Ngapartji , by Scott Rankin and Trevor Jamieson , recounts the story of the effects on the Pitjantjatjara people
of nuclear testing in the Western Desert during the Cold War . It is an example of the contemporary fusion of traditions of drama in Australia with
Pitjantjatjara actors being supported by a multicultural cast of Greek , Afghan , Japanese and New Zealand heritage . Architecture ( edit ) Main article :
Architecture of Australia Sydney Opera House ( foreground ) and Sydney Harbour Bridge Victorian era buildings in Collins Street , Melbourne Australia has three
architectural listings on UNESCO 's World Heritage list : Australian Convict Sites ( comprising a collection of separate sites around Australia , including Hyde
Park Barracks in Sydney , Port Arthur in Tasmania , and Fremantle Prison in Western Australia ) ; the Sydney Opera House ; and the Royal Exhibition Building in
Melbourne .
</item 11>

<item 12>
Culture of Australia
Culture of Australia - Wikipedia Culture of Australia Jump to : navigation , search Part of a series on the Culture of Australia History People ( show )
Australian people African Australian Albanian Australian American Australian Anglo - Celtic Australian Asian Australian Assyrian Australian Bosnian Australian
Chinese Australian Cornish Australian English Australian European Australian Filipino Australian Greek Australian Indian Australian Indigenous Australian Irish
Australian Italian Australian Japanese Australian Jewish Australian Korean Australian Latin American Australian Lebanese Australian Macedonian Australian
Pakistani Australian Scottish Australian Serbian Australian South African Australian Sudanese Australian Taiwanese Australian Welsh Australian Languages
Traditions ( show ) Humour Mythology and folklore ( show ) Mythology folklore Cuisine Festivals Religion ( show ) Aboriginal Christianity ( Roman Catholic
Anglican Uniting Church Presbyterian Baptist Lutheran Coptic Orthodox more ) Buddhism Islam Sikhism Judaism Hinduism Bahá'í Faith Irreligion Art ( show )
Architecture Literature ( show ) Comic books Music and performing arts ( show ) Music Performing arts Media ( show ) Radio Television Cinema Sport Monuments (
show ) World Heritage Sites Symbols ( show ) Flag Coat of arms Australia portal The culture of Australia is a Western culture , derived primarily from Britain
but also influenced by the unique geography of Australia , the diverse input of Aboriginal , Torres Strait Islander and other Australian people .
</item 12>

<item 13>
Culture of Australia
These wars profoundly affected Australia 's sense of nationhood and a proud military legend developed around the spirit of Australia 's ANZAC troops , who came
to symbolise the virtues of mateship , courage and endurance for the nation . The Australian colonies had a period of extensive multi-ethnic immigration during
the Australian gold rushes of the latter half of the 19th century , but following Federation in 1901 , the Parliament instigated the White Australia Policy that
gave preference to British migrants and ensured that Australia remained a predominantly Anglo - Celtic society until well into the 20th Century . The post-World
War II immigration program saw the policy dismantled by successive governments , permitting large numbers of Southern European , and later Asian and Middle
Eastern migrants to arrive . The Menzies Government ( 1949 - 1966 ) and Holt Government dismantled the legal barriers to multi-ethnic immigration and by the
1970s , the Whitlam and Fraser Governments were promoting multiculturalism . Countries of birth of Australian estimated resident population , 2006 Some States
and Territories of Australia retained discriminatory laws relating to voting rights for Aborigines into the 1960s , at which point full legal equality was
established .
</item 13>

<item 14>
Culture of Australia
1 Indigenous music 5.6. 2 Folk music and national songs 5.6. 3 Classical music 5.6. 4 Popular music 5.7 Dance 5.8 Television 6 Religion 7 Public holidays 8
Cuisine 8.1 Beverages 9 Clothing and apparel 10 Sport 10.1 Cricket 10.2 Football codes 10.3 Water sports 10.4 Other sports 11 Folklore 12 Attitudes , beliefs
and stereotypes 13 References Development of Australian culture ( edit ) Main article : History of Australia A Luritja man demonstrating method of attack with
boomerang under cover of shield ( 1920 ) The oldest surviving cultural traditions in Australia -- and some of the oldest surviving cultural traditions on earth
-- are those of Australia 's Aboriginal and Torres Strait Islander peoples . Their ancestors have inhabited Australia for between 40,000 and 60,000 years ,
living a hunter - gatherer lifestyle . In 2006 , the Indigenous population was estimated at 517,000 people , or 2.5 per cent of the total population .
</item 14>

<item 15>
Culture of Australia
Hyde Park Barracks , Sydney Convict architecture at Port Arthur , Tasmania Interior of St Mary 's Cathedral , Sydney The Royal Exhibition Building , Melbourne
Birdsville Hotel , an Australian pub in outback Queensland Parliament House , Canberra Federation Bungalow in Killara , Sydney A typical Queenslander house in
Brisbane Visual arts ( edit ) Main article : Visual arts of Australia See also : Indigenous Australian art Bradshaws in the Kimberley region of Western
Australia Sunbaker ( 1937 ) , an iconic photograph by Max Dupain Aboriginal rock art is the oldest continuous art tradition in the world , dating as far back as
60,000 years . From the Bradshaw and Wondjina imagery in the Kimberley to the Sydney rock engravings , it is spread across hundreds of thousands of sites ,
making Australia the richest continent in terms of prehistoric art . 19th century Indigenous activist William Barak painted ceremonial scenes , such as
corroborees . The Hermannsburg School , led by Albert Namatjira , received national fame in the 1950s for their desert watercolours . Leading critic Robert
Hughes saw contemporary Indigenous art as `` the last great art movement of the 20th century '' .
</item 15>

<item 16>
Culture of Australia
During the 1990s , a new crop of Australian stars were successful in Hollywood , including Russell Crowe , Cate Blanchett and Heath Ledger . Between 1996 and
2013 , Catherine Martin won four Academy Awards for her costume and production designs , the most for any Australian . Saw ( 2004 ) and Wolf Creek ( 2005 ) are
credited with the revival of Australian horror . The domestic film industry is also supported by US producers who produce in Australia following the decision by
Fox head Rupert Murdoch to utilise new studios in Melbourne and Sydney where filming could be completed well below US costs . Notable productions include The
Matrix , Star Wars episodes II and III , and Australia starring Nicole Kidman and Hugh Jackman . Music ( edit ) Main article : Music of Australia Indigenous
music ( edit ) Main article : Indigenous Australian music Didgeridoo performers Music is an integral part of Aboriginal culture . The most famous feature of
their music is the didgeridoo . This wooden instrument , used amongst the Aboriginal tribes of northern Australia , makes a distinctive droning sound and it has
been adopted by a wide variety of non-Aboriginal performers .
</item 16>

<item 17>
Culture of Australia
Although Sydney was initially used by the British as a place of banishment for prisoners , the arrival of the British laid the foundations for Australia 's
democratic institutions and rule of law , and introduced the long traditions of English literature , Western art and music , and Judeo - Christian ethics and
religious outlook to a new continent . The British Empire expanded across the whole continent and established six colonies . The colonies were originally penal
colonies , with the exception of South Australia , which was established as a `` free colony '' with no convicts and a vision for a territory with political and
religious freedoms , together with opportunities for wealth through business and pastoral investments . Contact between the indigenous Australians and the new
settlers ranged from cordiality to violent conflict , but the diseases brought by Europeans were devastating to Aboriginal populations and culture . According
to the historian Geoffrey Blainey , during the colonial period : `` Smallpox , measles , influenza and other new diseases swept from one Aboriginal camp to
another ... The main conqueror of Aborigines was to be disease and its ally , demoralisation . '' William Wentworth established Australia 's first political
party in 1835 to demand democratic government for New South Wales .
</item 17>

<item 18>
Culture of Australia
From this the notion of the larrikin Digger emerged , an important part of contemporary Australian identity . Attitudes , beliefs and stereotypes ( edit )
Critics and scholars have sometimes scrutinised Australian culture , with aspects of it loosely criticised for being kitsch , low - brow or rooted in poor taste
. The term `` cultural cringe '' was coined to describe this entrenched national inferiority complex which assumes ideas and cultures of other places are
automatically superior . Some links have been made between the cultural cringe and a perceived anti-intellectualism that has underpinned public life in
Australia . Some commentators have noted a decline in the cultural cringe in the 21st century , with a `` social change '' and wider reverence for Australian
culture . The phrase `` the lucky country '' , coined by Donald Horne , is a reference to Australia 's weather , lifestyle , and history . Ironically , Horne
was using the term to criticise the complacency of Australian society in the early 1960s . `` Mateship '' , or loyal fraternity is the code of conduct ,
particularly between men , although more recently also between men and women , stressing equality and friendship .
</item 18>

<item 19>
Culture of Australia
Aboriginal musicians have turned their hand to Western popular musical forms , often to considerable commercial success . Pioneers include Lionel Rose and Jimmy
Little , while notable contemporary examples include Archie Roach , Kev Carmody , the Warumpi Band , Troy Cassar - Daley and Yothu Yindi . Geoffrey Gurrumul
Yunupingu ( formerly of Yothu Yindi ) has attained international success singing contemporary music in English and in the language of the Yolngu . Christine Anu
is a successful Torres Strait Islander singer . Amongst young Australian aborigines , African - American and Aboriginal hip hop music and clothing is popular .
The Deadly Awards are an annual celebration of Aboriginal and Torres Strait Islander achievement in music , sport , entertainment and community . Folk music and
national songs ( edit ) Cover of Old Bush Songs , Banjo Paterson 's 1905 collection of bush ballads The national anthem of Australia is `` Advance Australia
Fair '' .
</item 19>

<item 20>
Culture of Australia
Australia Government . Archived from the original on 5 February 2010 . Retrieved 16 February 2010 . Jump up ^ `` Film in Australia -- Australia 's Culture
Portal '' . Cultureandrecreation.gov.au . Archived from the original on 17 February 2011 . Retrieved 2011 - 01 - 29 . Jump up ^ `` Australia in Brief : Culture
and the arts -- Department of Foreign Affairs and Trade '' . Dfat.gov.au. 1 July 2008 . Archived from the original on 15 December 2010 . Retrieved 2011 - 01 -
29 . Jump up ^ Davidson , Jim ( 1989 ) . `` Tasmanian Gothic '' , Meanjin 48 ( 2 ) , pp. 307 -- 324 Jump up ^ Smith , Vivian ( 2009 ) . `` Australian Colonial
Poetry , 1788 -- 1888 '' . In Pierce , Peter . The Cambridge History of Australian Literature . Cambridge University Press . pp. 73 -- 92 .
</item 20>
=== END ITEM id=ed82f43c63255c3c ===
