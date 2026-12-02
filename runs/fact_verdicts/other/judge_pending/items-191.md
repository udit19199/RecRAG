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

=== ITEM id=36012c23f561d0a9 ===
Gold sentences and facts:
Sentence 0: The music video for `` Total Eclipse of the Heart '' was directed by Russell Mulcahy and was filmed on location at the Holloway Sanatorium , a large Victorian Gothic hospital near Virginia Water , Surrey , England . The video features Bonnie Tyler clad in white , dreaming or fantasizing about her students in a boys ' boarding school . Young men are seen dancing and participating in various school activities and singing in a choir .
  Fact 0.0: The music video for 'Total Eclipse of the Heart' was directed by Russell Mulcahy.
  Fact 0.1: The music video for 'Total Eclipse of the Heart' was filmed on location at the Holloway Sanatorium.
  Fact 0.2: The Holloway Sanatorium is a large Victorian Gothic hospital.
  Fact 0.3: The Holloway Sanatorium is near Virginia Water, Surrey, England.
  Fact 0.4: The music video features Bonnie Tyler.
  Fact 0.5: In the music video, Bonnie Tyler is clad in white.
  Fact 0.6: In the music video, Bonnie Tyler is dreaming or fantasizing about her students in a boys' boarding school.
  Fact 0.7: In the music video, young men are seen dancing.
  Fact 0.8: In the music video, young men are seen participating in various school activities.
  Fact 0.9: In the music video, young men are seen singing in a choir.

Retrieved items:
<item 1>
Critics called “Total Eclipse of the Heart” an epic, melodramatic ballad, praising Bonnie Tyler’s raspy vocals and its portrayal of a turbulent relationship.
Russell Mulcahy’s video, filmed at Holloway Sanatorium, shows Tyler dreaming of boys at a boarding school; Gianfranco Zola later denied appearing in it. Tyler
performs the song at every concert and has performed it at the 1984 Grammys and during the 2017 solar eclipse. Live versions appear on
</item 1>

<item 2>
Total Eclipse of the Heart
Young men are seen dancing and participating in various school activities and singing in a choir . A long - running urban legend is that the boy who appears
throughout the video and who shakes Tyler 's hand at the end is former Italian footballer Gianfranco Zola . In a 2012 interview , Zola confirmed that he did not
appear in the video . Live performances ( edit ) Since the song 's release , Tyler performs `` Total Eclipse of the Heart '' in every concert she performs . ``
I sing it much better now than I used to , '' she told The Huffington Post . `` I think my voice is probably not as husky as it was , I think it 's mellowed a
bit . '' The song was performed at the 26th Annual Grammy Awards , held at the Shrine Auditorium , Los Angeles , on 28 February 1984 . Tyler performed a brief ,
live performance of this song on a Royal Caribbean cruise during the solar eclipse of 21 August 2017 . Live recordings of Tyler performing the song have been
released on her live albums Bonnie Tyler Live ( 2006 ) and Live in Germany 1993 ( 2011 ) .
</item 2>

<item 3>
Total Eclipse of the Heart
Total Eclipse of the Heart - wikipedia Total Eclipse of the Heart Jump to : navigation , search For the episode of `` The Vampire Diaries '' , see Total Eclipse
of the Heart ( The Vampire Diaries ) . `` Total Eclipse of the Heart '' Artwork for UK and some European releases Single by Bonnie Tyler from the album Faster
Than the Speed of Night B - side `` Take Me Back '' ( UK ) `` Straight from the Heart '' ( US ) Released Format 7 '' 12 '' CD Length 6 : 59 ( album version ) 5
: 53 ( 2013 re-recording for the album Rocks and Honey ) 5 : 32 ( music video version ) 4 : 35 ( 2011 single version ) 4 : 30 ( single version ) 3 : 49 ( 2005
re-recording for the album Wings ) Label Columbia Songwriter ( s ) Jim Steinman Producer ( s ) Jim Steinman Bonnie Tyler singles chronology `` Sayonara Tokyo ''
( 1981 ) `` Total Eclipse of the Heart '' ( 1983 ) `` Take Me Back '' ( 1983 ) `` Sayonara Tokyo '' ( 1981 ) `` Total Eclipse of the Heart
</item 3>

<item 4>
Total Eclipse of the Heart
; the singer who performed for this re-dub was Scott 's friend Felisha Noble using the pseudonym Persephone Maewyn . The video is still viewable on Funny or Die
's website , where it has received over 100,000 views , qualifying it for `` Immortal '' status since April 2012 . In 2010 , Tyler appeared in an advertisement
for MasterCard , performing a short parody of the song with its noted new lyric `` Turn around , Neville . '' She performed the original song in a similar
advertisement for Westpac in 2012 . Warby Parker produced a parody video in anticipation of the solar eclipse of August 21 , 2017 . See also ( edit ) 1983 in
British music List of best - selling singles List of Billboard Hot 100 number - one singles of 1983 List of number - one singles of 1983 ( Australia ) List of
number - one singles of 1983 ( Canada ) List of number - one singles of 1983 ( Ireland ) List of number - one singles in 1983 ( New Zealand ) References ( edit
) ^ Jump up to : `` Tyler releases new Total Eclipse '' .
</item 4>

<item 5>
Total Eclipse of the Heart
He also hand - picked the recording band for the song . `` Total Eclipse of the Heart '' had to be shortened for radio play . Tyler did not believe that the
song was radio - friendly at its full length ; the song was reduced from seven minutes and two seconds to four minutes and thirty seconds . The power ballad
remains Tyler 's most successful song , peaking at No. 1 in the United States , South Africa , Australia , New Zealand , Canada and the United Kingdom . At its
peak , it sold 60,000 copies per day , and approximately 6 million copies in total . It won the Variety Club award in the UK for best single of 1983 . The song
also made number 82 of VH1 's top 100 love songs . `` Total Eclipse of the Heart '' A sample of `` Total Eclipse of the Heart '' , performed by Bonnie Tyler .
Problems playing this file ? See media help . Tyler told Record Mirror that she thought the song was about `` someone who wants to love so badly she 's lying
there in complete darkness . ''
</item 5>

<item 6>
Solar eclipse of August 21, 2017
Jump up ^ `` Eclipse viewing party at Canada Aviation and Space Museum CTV News '' . ctvnews.com . Retrieved August 20 , 2017 . Jump up ^ `` Where to watch the
eclipse in the Toronto area Toronto Star '' . thestar.com . Retrieved August 26 , 2017 . Jump up ^ `` Bonnie Tyler Will Sing ' Total Eclipse of the Heart '
During the Actual Total Solar Eclipse '' . Space.com . Retrieved August 21 , 2017 . Jump up ^ `` Total Eclipse of the Sun '' ( PDF ) . Jump up ^ `` Local
Circumstances of the partial eclipse in Anadyr '' . Jump up ^ Littmann , Espenak , Willcox : Totality : Eclipses of the Sun . pp 253ff ^ Jump up to : Rubin ,
Molly ( August 15 , 2017 ) . `` How to watch the Great American Eclipse , no matter where you are in the world '' . Quartz . Retrieved August 18 , 2017 . Jump
up ^ Katz , A.J.
</item 6>

<item 7>
Total Eclipse of the Heart
Jump up ^ Wilson , Jess ( 20 March 2015 ) . `` Solar Eclipse : Spotify reveals streaming of Bonnie Tyler 's Total Eclipse of the Heart is up 214 per cent '' .
Daily Mirror . Retrieved 2 April 2015 . Jump up ^ Caulfield , Keith ( 21 August 2017 ) . `` ' Total Eclipse of the Heart ' Sales Rise More Than 500 % '' .
Billboard . Retrieved 21 August 2017 . Jump up ^ Pelletiere , Nicole ( 21 August 2017 ) . `` ' Total Eclipse of the Heart ' hits no . 1 on iTunes for solar
eclipse '' . ABC News . Retrieved 22 August 2017 . Jump up ^ Bruner , Raisa ( 16 August 2017 ) . `` Bonnie Tyler Will Sing ' Total Eclipse of the Heart ' During
the Actual Eclipse '' . Time . Retrieved 17 August 2017 . Jump up ^ Balfe , John ( 12 August 2014 ) . `` 80s Power Ballad queen Bonnie Tyler announced for
Electric Picnic '' . entertainment.ie .
</item 7>

<item 8>
Total Eclipse of the Heart
The song would have been released as the album 's second single but was cancelled due to their The Love Tour conflicts , though a promo release still reached
No. 5 on the radio charts in the Philippines . Three official remixes have been made for their version as well as a remix done by Jim Steinman , which was
ultimately rejected by the record label but has surfaced on the Internet . The song was released as promotional single on 2007 . Yuridia version ( edit )
Mexican singer Yuridia covered the song in Spanish as `` Eclipse Total del Amor '' from her second studio album Habla El Corazón in 2006 . The single peaked at
number 36 on the Billboard Latin Pop Songs chart . Parody versions ( edit ) A parody of the song and music video were published in 2009 , in what the fans and
makers call a `` literal video version '' , which is a type of video that replaces the original song lyrics with humorous lyrics describing the images in the
video . Time magazine listed it as the 6th best viral video of 2009 . This was also the 6th literal video produced by professional video editor David A. Scott
Jr.
</item 8>

<item 9>
Total Eclipse of the Heart
) `` Sayonara Tokyo '' ( 1981 ) `` Total Eclipse of the Heart '' ( 1983 ) `` Take Me Back '' ( 1983 ) Music video `` Total Eclipse Of The Heart '' on YouTube ``
Total Eclipse of the Heart '' is a song recorded by Welsh singer Bonnie Tyler . It was written and produced by Jim Steinman , and released on Tyler 's fifth
studio album , Faster Than the Speed of Night ( 1983 ) . The song was released as a single by Columbia Records on 11 February 1983 in the United Kingdom and on
31 May 1983 in the United States . The song became Tyler 's biggest career hit , topping the UK Singles Chart , and becoming the fifth - best - selling single
in 1983 in the United Kingdom . In the United States , the single spent four weeks at the top of the charts , and was Billboard 's number - six song of the year
for 1983 .
</item 9>

<item 10>
Total Eclipse of the Heart
Donald A. Guarisco , also from AllMusic , retrospectively reviewed Faster Than the Speed of Night , and noted the song as an `` epic ballad , '' describing the
whole album as `` rock at its most melodramatic . '' Jim Beviglia from American Songwriter said that Tyler 's raspy vocals helped to legitimize the `` melodrama
inherent in the lyrics , '' and described the song as a `` garment - rending , chest - beating ( and ) emotionally exhausting ballad '' that suits the throes of
a turbulent relationship . Music video ( edit ) Holloway Sanatorium steps , which feature in the video The music video for `` Total Eclipse of the Heart '' was
directed by Russell Mulcahy and was filmed on location at the Holloway Sanatorium , a large Victorian Gothic hospital near Virginia Water , Surrey , England .
The video features Bonnie Tyler clad in white , dreaming or fantasizing about her students in a boys ' boarding school . Young men are seen dancing and
participating in various school activities and singing in a choir .
</item 10>

<item 11>
Total Eclipse of the Heart
Steinman said in an interview with Playbill : with ' Total Eclipse of the Heart ' , I was trying to come up with a love song and I remembered I actually wrote
that to be a vampire love song . Its original title was ' Vampires in Love ' because I was working on a musical of Nosferatu , the other great vampire story .
If anyone listens to the lyrics , they 're really like vampire lines . It 's all about the darkness , the power of darkness and love 's place in the dark ... He
also told People magazine that he thought Tyler sounded like John Fogerty , and wrote the song `` to be a showpiece for her voice . '' Tyler described the song
as `` a challenge ( to sing ) , '' stating that she `` ( does n't ) like songs that anybody can sing . I like songs that need a lot of energy . '' After
Steinman presented her with the song she told The Times , `` I just had shivers right up my spine ... I could n't wait to actually get in and record it . ''
</item 11>

<item 12>
“Total Eclipse of the Heart” surged in popularity around the 2017 solar eclipse, reaching No. 1 on iTunes and seeing major increases in sales and streaming.
Bonnie Tyler performed it aboard the MS Oasis of the Seas during the eclipse, backed by DNCE. Tyler was also announced for 2014’s sold-out Electric Picnic;
rugby player Cian Healy won extra tickets for Ireland’s women’s rugby team with a comic miming video.
</item 12>

<item 13>
After leaving RCA in 1981, Bonnie Tyler recruited manager David Aspden and asked Jim Steinman to produce her. Steinman and Rory Dodd performed “Total Eclipse of
the Heart” for her in 1982, and Steinman selected the recording band. The song’s popularity surged during the 2015 and 2017 solar eclipses, with major increases
in streams and sales. Covers included Westlife’s promotional version and Yuridia’s Spanish-language “Eclipse Total del Amor
</item 13>

<item 14>
Total Eclipse of the Heart
Text is available under the Creative Commons Attribution - ShareAlike License ; additional terms may apply . By using this site , you agree to the Terms of Use
and Privacy Policy . Wikipedia ® is a registered trademark of the Wikimedia Foundation , Inc. , a non-profit organization . About Wikipedia
</item 14>

<item 15>
The passage lists sources about Bonnie Tyler’s “Total Eclipse of the Heart,” including its place among the best power ballads, chart ambitions, awards and
Grammy-era coverage, and its connection to Jim Steinman’s *Dance of the Vampires*. It also cites interviews and articles about Tyler’s career, plus coverage of
her performing the song during the 2017 solar eclipse.
</item 15>

<item 16>
The article’s references document “Total Eclipse of the Heart” chart information from sources including Apple, Ultratop, RPM, InfoDisc, GfK, the Irish Charts,
and Dutch chart services. The song is a 1983 Bonnie Tyler single written and produced by Jim Steinman, with a music video directed by Russell Mulcahy. It topped
charts in the US, UK, Australia, New Zealand, Norway, South Africa, Ireland, and Canada. The page also notes later versions
</item 16>

<item 17>
Total Eclipse of the Heart
( Sunset Strippers Verse Club Mix ) `` Total Eclipse of the Heart '' ( Sunset Strippers Dub Mix ) `` Total Eclipse of the Heart '' ( Sunset Strippers Radio Edit
) Cover versions and impact in Mainstream Media ( edit ) In a 2013 UK survey , the song came first in a list of most popular songs to sing in the shower , above
songs by Justin Bieber , Robbie Williams , One Direction and Elton John . In 2015 the song was voted by the British public as the nation 's third favourite
1980s number one in a poll for ITV . `` Total Eclipse of the Heart '' received substantial media attention during the solar eclipse of March 20 , 2015 . Tyler
's version received a 214 % increase of Spotify streams throughout the day . A similar impact was experienced during the solar eclipse of August 21 , 2017 ,
when Nielsen Music reported a 503 % increase in record sales . Around that time , the song hit number one on the iTunes chart .
</item 17>

<item 18>
Bonnie Tyler’s 1983 power ballad “Total Eclipse of the Heart,” written and produced by Jim Steinman for *Faster Than the Speed of Night*, became a global hit,
topping the US chart for four weeks and reaching No. 1 in the UK and numerous other countries. It sold about six million copies and earned multiple
certifications. Critics praised Tyler’s gritty vocals and its dramatic arrangement; Russell Mulcahy directed its boarding-school-themed video. The song resurged
during the
</item 18>

<item 19>
Total Eclipse of the Heart
230 . Jump up ^ Scott , David ( 16 April 2011 ) . `` Total Eclipse of the Heart : Literal Video Version '' . Retrieved 26 August 2017 . Jump up ^ Benedictus ,
Leo ( 21 April 2010 ) . `` A word on our sponsors : Total eclipse of the card '' . The Guardian . Retrieved 20 August 2014 . Jump up ^ `` Westpac brings in
Bonnie Tyler to sing at couple 's fantasy wedding '' . mUmBRELLA. 21 November 2012 . Retrieved 22 August 2014 . Jump up ^ Matthewson , Samantha ( 1 August 2017
) . `` This ' Total Eclipse of the Heart ' Parody Video for the 2017 Solar Eclipse Is Just Awesome '' . Space.com . Retrieved 3 August 2017 .
</item 19>

<item 20>
Total Eclipse of the Heart
Off the Post . 16 May 2012 . Retrieved 5 September 2014 . Jump up ^ `` Bonnie Tyler : ' Forget being a star - do it for the love of it ' '' . The Guardian . 10
May 2009 . Retrieved 16 March 2014 . Jump up ^ Frost , Caroline ( 7 May 2013 ) . `` Bonnie Tyler Interview : ' I Wo n't Mind If Believe In Me Gets Nil Points At
Eurovision Song Contest ' '' . The Huffington Post . Retrieved 26 August 2014 . Jump up ^ `` Jackson , Police top Grammy Awards list '' . The Michigan Daily .
29 February 1984 . Retrieved 26 August 2014 . Jump up ^ Mahtani , Melissa ( 21 August 2017 ) . `` Bonnie Tyler sings ' Total Eclipse ' live on CNN '' ( Press
release ) . CNN . Retrieved 22 August 2017 . Jump up ^ Reed , Ryan ( 16 August 2017 ) . `` Bonnie Tyler Will Sing ' Total Eclipse of the Heart ' During Solar
Eclipse '' . Rolling Stone .
</item 20>
=== END ITEM id=36012c23f561d0a9 ===

=== ITEM id=e91bd74f3d965c6a ===
Gold sentences and facts:
Sentence 0: Simplified reaction : C H O ( s ) + 6 O ( g ) → 6 CO ( g ) + 6 H O ( l ) + heat ΔG = − 2880 kJ per mol of C H O
  Fact 0.0: The simplified reaction is C H O (s) + 6 O (g) → 6 CO (g) + 6 H O (l) + heat.
  Fact 0.1: The free energy change ΔG is −2880 kJ per mol of C H O.

Retrieved items:
<item 1>
Cellular respiration
For multicellular organisms , during short bursts of strenuous activity , muscle cells use fermentation to supplement the ATP production from the slower aerobic
respiration , so fermentation may be used by a cell even before the oxygen levels are depleted , as is the case in sports that do not require athletes to pace
themselves , such as sprinting . Anaerobic respiration Main article : Anaerobic respiration Cellular respiration is the process by which biological fuels are
oxidised in the presence of an inorganic electron acceptor ( such as oxygen ) to produce large amounts of energy , to drive the bulk production of ATP .
Anaerobic respiration is used by some microorganisms in which neither oxygen ( aerobic respiration ) nor pyruvate derivatives ( fermentation ) is the final
electron acceptor . Rather , an inorganic acceptor such as sulfate or nitrate is used . Such organisms are typically found in unusual places such as underwater
caves or near hydrothermal vents at the bottom of the ocean .
</item 1>

<item 2>
Cellular respiration
Mitochondrial outer membrane is omitted . According to some of newer sources the ATP yield during aerobic respiration is not 36 -- 38 , but only about 30 -- 32
ATP molecules / 1 molecule of glucose , because : ATP : NADH + H and ATP : FADH ratios during the oxidative phosphorylation appear to be not 3 and 2 , but 2.5
and 1.5 respectively . Unlike in the substrate - level phosphorylation , the stoichiometry here is difficult to establish . ATP synthase produces 1 ATP / 3 H.
However the exchange of matrix ATP for cytosolic ADP and Pi ( antiport with OH or symport with H ) mediated by ATP -- ADP translocase and phosphate carrier
consumes 1 H / 1 ATP as a result of regeneration of the transmembrane potential changed during this transfer , so the net ratio is 1 ATP : 4 H . The
mitochondrial electron transport chain proton pump transfers across the inner membrane 10 H / 1 NADH + H ( 4 + 2 + 4 ) or 6 H / 1 FADH ( 2 + 4 ) .
</item 2>

<item 3>
Cellular respiration
The pyruvate is not transported into the mitochondrion , but remains in the cytoplasm , where it is converted to waste products that may be removed from the
cell . This serves the purpose of oxidizing the electron carriers so that they can perform glycolysis again and removing the excess pyruvate . Fermentation
oxidizes NADH to NAD+ so it can be re-used in glycolysis . In the absence of oxygen , fermentation prevents the buildup of NADH in the cytoplasm and provides
NAD+ for glycolysis . This waste product varies depending on the organism . In skeletal muscles , the waste product is lactic acid . This type of fermentation
is called lactic acid fermentation . In strenuous exercise , when energy demands exceed energy supply , the respiratory chain can not process all of the
hydrogen atoms joined by NADH . During anaerobic glycolysis , NAD+ regenerates when pairs of hydrogen combine with pyruvate to form lactate . Lactate formation
is catalyzed by lactate dehydrogenase in a reversible reaction .
</item 3>

<item 4>
Cellular respiration
Glycolysis pay - off phase Substrate - level phosphorylation 2 NADH 3 or 5 Oxidative phosphorylation : Each NADH produces net 1.5 ATP ( instead of usual 2.5 )
due to NADH transport over the mitochondrial membrane Oxidative decarboxylation of pyruvate 2 NADH 5 Oxidative phosphorylation Krebs cycle Substrate - level
phosphorylation 6 NADH 15 Oxidative phosphorylation 2 FADH Oxidative phosphorylation Total yield 30 or 32 ATP From the complete oxidation of one glucose
molecule to carbon dioxide and oxidation of all the reduced coenzymes . Although there is a theoretical yield of 38 ATP molecules per glucose during cellular
respiration , such conditions are generally not realized because of losses such as the cost of moving pyruvate ( from glycolysis ) , phosphate , and ADP (
substrates for ATP synthesis ) into the mitochondria . All are actively transported using carriers that utilize the stored energy in the proton electrochemical
gradient .
</item 4>

<item 5>
Cellular respiration
During the pay - off phase of glycolysis , four phosphate groups are transferred to ADP by substrate - level phosphorylation to make four ATP , and two NADH are
produced when the pyruvate are oxidized . The overall reaction can be expressed this way : Glucose + 2 NAD + 2 P + 2 ADP → 2 pyruvate + 2 NADH + 2 ATP + 2 H + 2
H O + heat Starting with glucose , 1 ATP is used to donate a phosphate to glucose to produce glucose 6 - phosphate . Glycogen can be converted into glucose 6 -
phosphate as well with the help of glycogen phosphorylase . During energy metabolism , glucose 6 - phosphate becomes fructose 6 - phosphate . An additional ATP
is used to phosphorylate fructose 6 - phosphate into fructose 1 , 6 - disphosphate by the help of phosphofructokinase . Fructose 1 , 6 - diphosphate then splits
into two phosphorylated molecules with three carbon chains which later degrades into pyruvate .
</item 5>

<item 6>
Cellular respiration
5 ATP ( if glycerol phosphate shuttle transfers hydrogen atoms ) or 2 × 2.5 ATP ( malate - aspartate shuttle ) 2 NADH + H from the oxidative decarboxylation of
pyruvate and 6 from Krebs cycle : 8 × 2.5 ATP 2 FADH from the Krebs cycle : 2 × 1.5 ATP Altogether this gives 4 + 3 ( or 5 ) + 20 + 3 = 30 ( or 32 ) ATP per
molecule of glucose The total ATP yield in ethanol or lactic acid fermentation is only 2 molecules coming from glycolysis , because pyruvate is not transferred
to the mitochondrion and finally oxidized to the carbon dioxide ( CO ) , but reduced to ethanol or lactic acid in the cytoplasm . Fermentation Main article :
Fermentation Without oxygen , pyruvate ( pyruvic acid ) is not metabolized by cellular respiration but undergoes a process of fermentation .
</item 6>

<item 7>
Cellular respiration
So the final stoichiometry is 1 NADH + H : 10 H : 10 / 4 ATP = 1 NADH + H : 2.5 ATP 1 FADH : 6 H : 6 / 4 ATP = 1 FADH : 1.5 ATP ATP : NADH + H coming from
glycolysis ratio during the oxidative phosphorylation is 1.5 , as for FADH , if hydrogen atoms ( 2H + 2e ) are transferred from cytosolic NADH + H to
mitochondrial FAD by the glycerol phosphate shuttle located in the inner mitochondrial membrane . 2.5 in case of malate - aspartate shuttle transferring
hydrogen atoms from cytosolic NADH + H to mitochondrial NAD So finally we have , per molecule of glucose Substrate - level phosphorylation : 2 ATP from
glycolysis + 2 ATP ( directly GTP ) from Krebs cycle Oxidative phosphorylation 2 NADH + H from glycolysis : 2 × 1.5 ATP ( if glycerol phosphate shuttle
transfers hydrogen atoms ) or 2 × 2.
</item 7>

<item 8>
Cellular respiration
Contents ( hide ) 1 Aerobic respiration 1.1 Aerobic respiration summed up 1.2 Glycolysis 1.3 Oxidative decarboxylation of pyruvate 1.4 Citric acid cycle 1.5
Oxidative phosphorylation 2 Efficiency of ATP production 3 Fermentation 4 Anaerobic respiration 5 See also 6 References 7 External links Aerobic respiration
Aerobic respiration ( red arrows ) is the main means by which both fungi and animals utilize chemical energy in the form of organic compounds that were
previously created through photosynthesis ( green arrow ) . Aerobic respiration requires oxygen ( O ) in order to create ATP . Although carbohydrates , fats ,
and proteins are consumed as reactants , it is the preferred method of pyruvate breakdown in glycolysis and requires that pyruvate enter the mitochondria in
order to be fully oxidized by the Krebs cycle .
</item 8>

<item 9>
Cellular respiration
Obviously this reduces the theoretical efficiency of the whole process and the likely maximum is closer to 28 -- 30 ATP molecules . In practice the efficiency
may be even lower because the inner membrane of the mitochondria is slightly leaky to protons . Other factors may also dissipate the proton gradient creating an
apparently leaky mitochondria . An uncoupling protein known as thermogenin is expressed in some cell types and is a channel that can transport protons . When
this protein is active in the inner membrane it short circuits the coupling between the electron transport chain and ATP synthesis . The potential energy from
the proton gradient is not used to make ATP but generates heat . This is particularly important in brown fat thermogenesis of newborn and hibernating mammals .
Stoichiometry of aerobic respiration and most known fermentation types in eucaryotic cell . Numbers in circles indicate counts of carbon atoms in molecules , C6
is glucose C H O , C1 carbon dioxide CO . Mitochondrial outer membrane is omitted .
</item 9>

<item 10>
Cellular respiration
Aerobic respiration summed up 1 . Glycolysis : -- - 2 ATPs + Glucose → 2 Pyruvic Acid + 4 Hydrogen + 4 ATPs 2 . Formation of Acetyl CoA : -- - 2 Pyruvic Acid +
2 CoA → 2 Acetyl CoA + 2 Carbon Dioxide + 2 Hydrogen 3 . Krebs Cycle : -- - 2 Acetyl CoA + 3 O2 → 6 Hydrogen + 4 Carbon Dioxide + 2 ATPs 4 . Electron Transport
System : -- - 12 Hydrogen + 3 O2 → 6 Water + 32 ATPs Overall Reaction : -- - Glucose + 6 O2 → 6 Carbon Dioxide + 6 Water + 36 ATPs Glycolysis Out of the
cytoplasm it goes into the Krebs cycle with the acetyl CoA . It then mixes with CO and makes 2 ATP , NADH , and FADH . From there the NADH and FADH go into the
NADH reductase , which produces the enzyme .
</item 10>

<item 11>
Cellular respiration
The NADH pulls the enzyme 's electrons to send through the electron transport chain . The electron transport chain pulls H ions through the chain . From the
electron transport chain , the released hydrogen ions make ADP for an end result of 32 ATP . O attracts itself to the left over electron to make water . Lastly
, ATP leaves through the ATP channel and out of the mitochondria . Main article : Glycolysis Glycolysis is a metabolic pathway that takes place in the cytosol
of cells in all living organisms . This pathway can function with or without the presence of oxygen . In humans , aerobic conditions produce pyruvate and
anaerobic conditions produce lactate . In aerobic conditions , the process converts one molecule of glucose into two molecules of pyruvate ( pyruvic acid ) ,
generating energy in the form of two net molecules of ATP . Four molecules of ATP per glucose are actually produced , however , two are consumed as part of the
preparatory phase . The initial phosphorylation of glucose is required to increase the reactivity ( decrease its stability ) in order for the molecule to be
cleaved into two pyruvate molecules by the enzyme aldolase .
</item 11>

<item 12>
Cellular respiration
Glycolysis can be literally translated as `` sugar splitting '' . Oxidative decarboxylation of pyruvate Main article : Pyruvate decarboxylation Pyruvate is
oxidized to acetyl - CoA and CO by the pyruvate dehydrogenase complex ( PDC ) . The PDC contains multiple copies of three enzymes and is located in the
mitochondria of eukaryotic cells and in the cytosol of prokaryotes . In the conversion of pyruvate to acetyl - CoA , one molecule of NADH and one molecule of CO
is formed . Citric acid cycle Main article : Citric acid cycle This is also called the Krebs cycle or the tricarboxylic acid cycle . When oxygen is present ,
acetyl - CoA is produced from the pyruvate molecules created from glycolysis . Once acetyl - CoA is formed , aerobic or anaerobic respiration can occur . When
oxygen is present , the mitochondria will undergo aerobic respiration which leads to the Krebs cycle .
</item 12>

<item 13>
Cellular respiration
Lactate can also be used as an indirect precursor for liver glycogen . During recovery , when oxygen becomes available , NAD+ attaches to hydrogen from lactate
to form ATP . In yeast , the waste products are ethanol and carbon dioxide . This type of fermentation is known as alcoholic or ethanol fermentation . The ATP
generated in this process is made by substrate - level phosphorylation , which does not require oxygen . Fermentation is less efficient at using the energy from
glucose : only 2 ATP are produced per glucose , compared to the 38 ATP per glucose nominally produced by aerobic respiration . This is because the waste
products of fermentation still contain chemical potential energy that can be released by oxidation . Ethanol , for example , can be burned in an internal
combustion engine like gasoline . Glycolytic ATP , however , is created more quickly . For prokaryotes to continue a rapid growth rate when they are shifted
from an aerobic environment to an anaerobic environment , they must increase the rate of the glycolytic reactions .
</item 13>

<item 14>
Cellular respiration
Biology textbooks often state that 38 ATP molecules can be made per oxidised glucose molecule during cellular respiration ( 2 from glycolysis , 2 from the Krebs
cycle , and about 34 from the electron transport system ) . However , this maximum yield is never quite reached because of losses due to leaky membranes as well
as the cost of moving pyruvate and ADP into the mitochondrial matrix , and current estimates range around 29 to 30 ATP per glucose . Aerobic metabolism is up to
15 times more efficient than anaerobic metabolism ( which yields 2 molecules ATP per 1 molecule glucose ) . However some anaerobic organisms , such as
methanogens are able to continue with anaerobic respiration , yielding more ATP by using other inorganic molecules ( not oxygen ) as final electron acceptors in
the electron transport chain . They share the initial pathway of glycolysis but aerobic metabolism continues with the Krebs cycle and oxidative phosphorylation
. The post-glycolytic reactions take place in the mitochondria in eukaryotic cells , and in the cytoplasm in prokaryotic cells . Aerobic respiration summed up 1
.
</item 14>

<item 15>
Cellular respiration
The products of this process are carbon dioxide and water , but the energy transferred is used to break bonds in ADP as the third phosphate group is added to
form ATP ( adenosine triphosphate ) , by substrate - level phosphorylation , NADH and FADH Simplified reaction : C H O ( s ) + 6 O ( g ) → 6 CO ( g ) + 6 H O (
l ) + heat ΔG = − 2880 kJ per mol of C H O The negative ΔG indicates that the reaction can occur spontaneously . The potential of NADH and FADH is converted to
more ATP through an electron transport chain with oxygen as the `` terminal electron acceptor '' . Most of the ATP produced by aerobic cellular respiration is
made by oxidative phosphorylation . This works by the energy released in the consumption of pyruvate being used to create a chemiosmotic potential by pumping
protons across a membrane . This potential is then used to drive ATP synthase and produce ATP from ADP and a phosphate group .
</item 15>

<item 16>
Photosynthesis
Under these conditions , CO will decrease and oxygen gas , produced by the light reactions of photosynthesis , will increase , causing an increase of
photorespiration by the oxygenase activity of ribulose - 1 , 5 - bisphosphate carboxylase / oxygenase and decrease in carbon fixation . Some plants have evolved
mechanisms to increase the CO concentration in the leaves under these conditions . Main article : C4 carbon fixation Plants that use the C carbon fixation
process chemically fix carbon dioxide in the cells of the mesophyll by adding it to the three - carbon molecule phosphoenolpyruvate ( PEP ) , a reaction
catalyzed by an enzyme called PEP carboxylase , creating the four - carbon organic acid oxaloacetic acid . Oxaloacetic acid or malate synthesized by this
process is then translocated to specialized bundle sheath cells where the enzyme RuBisCO and other Calvin cycle enzymes are located , and where CO released by
decarboxylation of the four - carbon acids is then fixed by RuBisCO activity to the three - carbon 3 - phosphoglyceric acids .
</item 16>

<item 17>
Cellular respiration
168 . ^ Jump up to : `` Cellular Respiration '' ( PDF ) . Archived ( PDF ) from the original on 2017 - 05 - 10 . Jump up ^ Porter , R. ; Brand , M. ( 1
September 1995 ) . `` Mitochondrial proton conductance and H+ / O ratio are independent of electron transport rate in isolated hepatocytes '' . The Biochemical
Journal ( Free full text ) . 310 ( Pt 2 ) : 379 -- 382 . doi : 10.1042 / bj3100379 . ISSN 0264 - 6021 . PMC 1135905 . PMID 7654171 . ^ Jump up to : Stryer ,
Lubert ( 1995 ) . Biochemistry ( fourth ed . ) . New York -- Basingstoke : W.H. Freeman and Company . ISBN 978 - 0716720096 . External links A detailed
description of respiration vs.
</item 17>

<item 18>
Cellular respiration
The electrons are finally transferred to exogenous oxygen and , with the addition of two protons , water is formed . Efficiency of ATP production The table
below describes the reactions involved when one glucose molecule is fully oxidized into carbon dioxide . It is assumed that all the reduced coenzymes are
oxidized by the electron transport chain and used for oxidative phosphorylation . Step coenzyme yield ATP yield Source of ATP Glycolysis preparatory phase − 2
Phosphorylation of glucose and fructose 6 - phosphate uses two ATP from the cytoplasm .
</item 18>

<item 19>
Cellular respiration
Isocitrate is modified to become α - ketoglutarate ( 5 carbons ) , succinyl - CoA , succinate , fumarate , malate , and , finally , oxaloacetate . The net gain
of high - energy compounds from one cycle is 3 NADH , 1 FADH , and 1 GTP ; the GTP may subsequently be used to produce ATP . Thus , the total yield from 1
glucose molecule ( 2 pyruvate molecules ) is 6 NADH , 2 FADH , and 2 ATP . Oxidative phosphorylation Main articles : Oxidative phosphorylation , Electron
transport chain , Electrochemical gradient , and ATP synthase In eukaryotes , oxidative phosphorylation occurs in the mitochondrial cristae . It comprises the
electron transport chain that establishes a proton gradient ( chemiosmotic potential ) across the boundary of inner membrane by oxidizing the NADH produced from
the Krebs cycle . ATP is synthesized by the ATP synthase enzyme when the chemiosmotic gradient is used to drive the phosphorylation of ADP .
</item 19>

<item 20>
Cellular respiration
However , if oxygen is not present , fermentation of the pyruvate molecule will occur . In the presence of oxygen , when acetyl - CoA is produced , the molecule
then enters the citric acid cycle ( Krebs cycle ) inside the mitochondrial matrix , and is oxidized to CO while at the same time reducing NAD to NADH . NADH can
be used by the electron transport chain to create further ATP as part of oxidative phosphorylation . To fully oxidize the equivalent of one glucose molecule ,
two acetyl - CoA must be metabolized by the Krebs cycle . Two waste products , H O and CO , are created during this cycle . The citric acid cycle is an 8 - step
process involving 18 different enzymes and co-enzymes . During the cycle , acetyl - CoA ( 2 carbons ) + oxaloacetate ( 4 carbons ) yields citrate ( 6 carbons )
, which is rearranged to a more reactive form called isocitrate ( 6 carbons ) .
</item 20>
=== END ITEM id=e91bd74f3d965c6a ===

=== ITEM id=f2f858cf89091e0c ===
Gold sentences and facts:
Sentence 0: Teri Garr as Mrs. Ramsay , Alec 's mother
  Fact 0.0: Teri Garr played the role of Mrs. Ramsay
  Fact 0.1: Mrs. Ramsay is Alec's mother

Retrieved items:
<item 1>
The Black Stallion (film)
Alec 's father rescues Alec from his attacker but the life jacket is lost and father & son are separated . The black stallion breaks free from his compartment
and then jumps into the sea . Alec himself is swept overboard by a gigantic wave . Once in the water , he swims toward the stallion and managed to grab hold of
the ropes that were previously restraining the stallion . Alec wakes on the shore of a deserted island and starts to explore . He finds the stallion caught in
his restraints with the ropes stuck between the rocks . With his knife , Alec manages to free the stallion once again and the stallion runs away . For a time ,
the two keep their distance . Alec discovers means to survive by catching fish and seaweed . As Alec suddenly faces a cobra eye to eye , the Black comes to the
rescue and kills the snake , only to run off again . By now , Alec decides to try to get closer to the horse and offer him some seaweed . The hungry stallion
finds himself unable to resist , but visibly struggles with his distrust for humans .
</item 1>

<item 2>
The Black Stallion (film)
After being rescued , they are set on entering a race challenging two champion horses . The film is adapted by Melissa Mathison , Jeanne Rosenberg and William
D. Wittliff . It is directed by Carroll Ballard . The movie stars Kelly Reno , Mickey Rooney , Teri Garr , Hoyt Axton , and the Arabian horse Cass Ole . The
film features music by Carmine Coppola , the father of Hollywood producer Francis Ford Coppola , who was the executive producer of the film . Contents ( hide )
1 Plot 2 Cast 2.1 Horses 3 Awards and honors 3.1 Academy Awards 3.2 Golden Globe Awards 3.3 British Academy Awards 3.4 LA Film Critics Awards 3.5 Others 4
Sequel , prequel and television series 5 See also 6 References 7 External links Plot ( edit ) In 1946 Alec Ramsey is aboard the steamer Drake off the coast of
North Africa , where he sees a wild black stallion being forced into a makeshift stable compartment and heavily restrained by ropes leading to his halter .
</item 2>

<item 3>
The Black Stallion (film)
The Black stallion ( film ) - wikipedia The Black stallion ( film ) Jump to : navigation , search The Black Stallion 1979 poster Directed by Carroll Ballard
Produced by Fred Roos Francis Ford Coppola Tom Sternberg Screenplay by Melissa Mathison Jeanne Rosenberg William D. Wittliff Based on The Black Stallion by
Walter Farley Starring Kelly Reno Mickey Rooney Teri Garr Music by Carmine Coppola Cinematography Caleb Deschanel Edited by Robert Dalva Production company
American Zoetrope Distributed by United Artists Release date October 17 , 1979 ( 1979 - 10 - 17 ) Running time 118 minutes Country United States Language
English Budget $2.7 million Box office $37.8 million The Black Stallion is a 1979 American adventure film based on the 1941 classic children 's novel The Black
Stallion by Walter Farley . But the film starts in 1946 , five years after the book was published . It tells the story of Alec Ramsey , who is shipwrecked on a
deserted island with a wild Arabian stallion whom he befriends .
</item 3>

<item 4>
The Mother (How I Met Your Mother)
In `` The Locket '' , Tracy meets Lily on a train journey . In `` Bass Player Wanted '' , the Mother picks up a hitchhiking Marshall , carrying his son Marvin ,
on her way to Farhampton Inn . On their way , it is revealed that the Mother is a bass player in the band , that is scheduled to play at the wedding reception .
But the band 's leader , Darren , forced her to quit . The Mother ultimately decides to confront Darren and retake the band . She ends up alone at the bar , and
while practicing a speech to give Darren , Darren walks up to her furious the groom 's best man punched him for `` no reason . '' Amused by this , the Mother
laughs , and Darren quits the band in anger . In `` How Your Mother Met Me '' , it is shown that after this incident , the Mother returns to Louis ' summer
cottage not far from the Farhampton Inn where she has been staying for the duration of the wedding weekend . As she walks in the door , Louis proposes to her ,
but she goes outside to think about it for a few minutes .
</item 4>

<item 5>
When Calls the Heart
She has a daughter Rosaleen . In season 1 's `` A Telling Silence , '' Rosaleen has trouble in school because she misses her father so much . When she runs away
, Elizabeth finds her in the mine , feeling guilty that she did n't bring her father his lunch the day of the disaster because she wanted to play with a friend
instead . She fears her mother will blame her , but Elizabeth convinces her that Molly will `` say that she loves her more than life itself . '' Molly is
reunited with her daughter , to the joy of the town 's people . In season 2 's `` With All My Heart , '' Lee feels it 's time to `` play hard to get '' with
Rosemary , so he enlists help from Molly . She pretends to be interested in him romantically . This ploy works and Rosemary admits that she does in fact like
him . Molly is a kind woman and was among the first to welcome Elizabeth to town . Clara Stanton is the wife of Abigail 's late son Peter , and is a sweet ,
quiet , and sensitive young woman .
</item 5>

<item 6>
The Black Stallion (film)
wikipedia.org/w/index.php?title=The_Black_Stallion_(film)&oldid=836268326 '' Categories : 1979 films English - language films American children 's films Films
about horses United States National Film Registry films United Artists films American Zoetrope films Directorial debut films Films shot in Sardinia Films
directed by Carroll Ballard Films that won the Best Sound Editing Academy Award Horse racing films Screenplays by Melissa Mathison American films Films set on
islands Films set in 1946 Hidden categories : Pages using div col with deprecated parameters Talk Contents About Wikipedia Català Dansk Deutsch Español فارسی
Français Bahasa Indonesia Italiano Bahasa Melayu Nederlands 日本 語 Polski Português Русский Svenska 6 more Edit links This page was last edited on 13 April 2018 ,
at 18 : 25 . About Wikipedia
</item 6>

<item 7>
Uncle Tom's Cabin
Black media outlets of the time praised the film , but the studio -- fearful of a backlash from Southern and white film audiences -- ended up cutting out
controversial scenes , including the film 's opening sequence at a slave auction ( in which a mother is torn away from her baby ) . The story was adapted by
Harvey F. Pollard , Thew and A.P. Younger , with titles by Walter Anthony . It starred James B. Lowe , Virginia Grey , George Siegmann , Margarita Fischer ,
Mona Ray and Madame Sul - Te - Wan . For several decades after the end of the silent film era , the subject matter of Stowe 's novel was judged too sensitive
for further film interpretation . In 1946 , Metro - Goldwyn - Mayer considered filming the story but ceased production after protests led by the National
Association for the Advancement of Colored People . A movie poster from Kroger Babb 's 1965 production of Uncle Tom 's Cabin A German - language version , Onkel
Toms Hütte , directed by Géza von Radványi , was released in 1965 and was presented in the United States by exploitation film presenter Kroger Babb .
</item 7>

<item 8>
The Black Stallion (film)
He falls behind , but the Black wo n't stop . When Alec regains his balance , the Black is well on his way to catch up with his opponents . Alec now encourages
the Black to run as fast as he can , remembering the wild rides on the island , as they catch up . The Black eventually wins by two lengths . Cast ( edit )
Kelly Reno as Alec Ramsay Mickey Rooney as Henry Dailey Teri Garr as Mrs. Ramsay , Alec 's mother Hoyt Axton as Mr. Ramsay , Alec 's father Clarence Muse as
Snoe Michael Higgins as Jim Neville Ed McNamara as Jake Doghmi Larbi as Arab John Burton as Jockey No. 1 John Buchanan as Jockey No.
</item 8>

<item 9>
The Black Stallion (film)
Napoleon was portrayed by Junior , who previously appeared in National Lampoon 's Animal House as Trooper , Niedermeyer 's horse . Awards and honors ( edit )
Academy Awards ( edit ) The film received two nominations for the Academy Awards : Mickey Rooney was nominated for Best Actor in a Supporting Role . Robert
Dalva was nominated for Best Film Editing . In addition , Alan Splet was awarded with a Special Achievement Award for sound editing . Golden Globe Awards ( edit
) Carmine Coppola was nominated for Best Original Score at the Golden Globe Awards . He later won the award in this category for his score of Apocalypse Now .
British Academy Awards ( edit ) Caleb Deschanel was nominated for Best Cinematography by the British Academy of Film and Television Arts Awards . La film
Critics Awards ( edit ) The film received two awards from the Los Angeles Film Critics Association Awards for Best Cinematography ( Caleb Deschanel ) and Best
Music ( Carmine Coppola ) . Others ( edit ) The film also won the 1979 National Society of Film Critics award for Best Cinematography .
</item 9>

<item 10>
The Black Stallion (film)
American Film Institute . Retrieved 2016 - 08 - 20 . External links ( edit ) Official website The Black Stallion on IMDb The Black Stallion at AllMovie The
Black Stallion at Rotten Tomatoes The Black Stallion at Box Office Mojo The Black Stallion at the TCM Movie Database The Black Stallion by Walter Farley Books
The Black Stallion book series Films The Black Stallion ( 1979 ) The Black Stallion Returns ( 1983 ) The Young Black Stallion ( 2003 ) Television The Adventures
of the Black Stallion ( 1990 - 1993 ) Related Cass Ole El Mokhtar Docs Keepin Time Films directed by Carroll Ballard The Black Stallion ( 1979 ) Never Cry Wolf
( 1983 ) Nutcracker : The Motion Picture ( 1986 ) Wind ( 1992 ) Fly Away Home ( 1996 ) Duma ( 2005 ) Retrieved from `` https://en.wikipedia.org/w/index.
</item 10>

<item 11>
The Black Stallion (film)
Henry allows Alec to keep the Black in his barn . When Alec wonders how fast the Black is , Alec and Henry decide to train the Black for the racetrack , while
Henry teaches Alec how to be a jockey . The Black surprises Henry with his speed . Henry immediately starts plotting to get the Black into a match race between
two of the country 's current champions , to be held at Santa Anita , California . To do that , he sets up a secret demonstration at night where the press can
witness his speed , keeping the identity of Alec and the Black secret . The news about the mystery horse is soon widespread and the Black is entered into the
race . The race is the most anticipated horse - racing event of the year . Before the two champions and the Black enter the starting gate , the Black gets into
a fight with one of his opponents , wounding his leg . Alec does not see the wound until he is in the gate . As he dismounts , the bell rings and the horses
take off . Alec desperately tries to stay on his horse and trying to stop him . He falls behind , but the Black wo n't stop .
</item 11>

<item 12>
The Mother (How I Met Your Mother)
In the video , future Ted is heard saying , `` ... When I think how lucky I am to wake up next to your mom every morning , I ca n't help but be amazed how easy
it all really was ... '' , indirectly stating that The Mother is alive . The video ends right after the train passes at Farhampton station and credits start
rolling , implying that Ted never went back to Robin as he lived a successful married life with Tracy Mosby . Contents ( hide ) 1 Casting 2 Character history
2.1 Name 3 Death 4 Notes 5 References Casting ( edit ) During its first eight seasons , the successful sitcom How I Met Your Mother often hinted at the unseen
character of The Mother . Well - known actresses often made guest appearances on the show . Many fans expected that another would play one of the most - wanted
roles in Hollywood , but creators Carter Bays and Craig Thomas wanted an unknown .
</item 12>

<item 13>
The Deer Hunter
Cazale never saw the finished film . Meryl Streep as Linda . Prior to The Deer Hunter , Streep was seen briefly in Fred Zinnemann 's Julia ( 1977 ) and the
eight - hour miniseries Holocaust ( 1978 ) . In the screenplay , Streep 's role was negligible . Cimino explained the set - up to Streep and suggested that she
write her own lines . George Dzundza as John Welsh Pierre Segui as Julien Grinda Shirley Stoler as Steven 's mother Chuck Aspegren as Peter `` Axel '' Axelrod .
Aspegren was not an actor ; he was the foreman at an East Chicago steelworks visited early in pre-production by De Niro and Cimino . They were so impressed with
him that they offered him the role . He was the second person to be cast in the film , after De Niro . Rutanya Alda as Angela Ludhjduravic - Pushkov Amy Wright
as Bridesmaid Joe Grifasi as Bandleader While producer Deeley was pleased with the revised script , he was still concerned about being able to sell the film .
</item 13>

<item 14>
The Black Stallion (film)
1 John Buchanan as Jockey No. 2 Kristen Vigard as Becky Fausto Tozzi as Rescue Captain John Karlsen as Archeologist Leopoldo Trieste as Priest Frank Cousins as
African Chieftain Don Hudson as Zaurog Marne Maitland as Drake Captain Tom Dahlgren as Veterinarian Horses ( edit ) Cass Ole , a champion Arabian stallion , was
featured in most of the movie 's scenes , with Fae Jur , another black Arabian stallion , being his main double . Fae Jur 's main scene is the one where Alec is
trying to gain the trust of the Black on the beach . Two other stunt doubles were used for running , fighting and swimming scenes . El Mokhtar , an Egyptian
Arabian racehorse , was the producers ' first choice to portray the Black , but they were unable to secure his services for the film from his owners , who
declined any offers . He does appear in The Black Stallion Returns , alongside Cass Ole , by which time the studio bought out the syndicate of owners in order
to secure El Mokhtar 's services .
</item 14>

<item 15>
The Black Stallion (film)
Captivated by the horse , Alec later sneaks to the horse to feed him some sugar cubes , but he is caught by the horse 's supposed owner , who tells him in
Arabic to stay away from Shetan and shoves the boy away . Later in their cabin , Alec 's father shows Alec his winnings from a card game and gives him a pocket
knife and a small statue of Bucephalus , and tells the story of how Alexander the Great became Bucephalus ' master . Later that night , Alec is thrown out of
his bunk ; he grabs his knife and his Bucephalus statue and joins his father on the other side of the cabin . His father puts Alec into a life jacket and they
struggle with the rest of the passengers to get on deck . The ship is in flames and has started to sink . Alec 's father leaves him by the compartment holding
The Black to go help the crew . In the chaos , Alec opens the compartment hatch but is attacked by Shetan 's owner who cuts Alec 's life jacket off him so he
can take it for himself .
</item 15>

<item 16>
The Black Stallion (film)
The hungry stallion finds himself unable to resist , but visibly struggles with his distrust for humans . Eventually , the hunger wins and he takes Alec 's
offer ; their bond has been sealed and the two are now inseparable . Alec even manages to ride the unbroken horse , after many times falling off the horse . One
day , a fishing ship arrives , rescuing both Alec and the stallion . Back home in Flushing , NY , Alec is given a hero 's welcome . The Black has a temporary
home in Alec 's backyard , but a garbage man not knowing that there is a wild horse in the backyard is chased by the Black , who races off down the street after
being spooked by a passing car . Alec chases after him through every part of town , but loses track of him . The next day , Alec meets Snoe ( and Napoleon ) who
tell him where the Black is . Alec finds the stallion in the barn of Henry Dailey , a retired jockey and racehorse trainer , who apparently spent all night
catching the Black . Henry allows Alec to keep the Black in his barn .
</item 16>

<item 17>
The Black Stallion (film)
The Numbers . Retrieved January 28 , 2012 . Jump up ^ `` Junior '' . Internet Movie Database . Retrieved 2011 - 02 - 02 . Jump up ^ Cannady , Sheryl ( 2002 - 12
- 17 ) . `` Librarian of Congress Adds 25 Films to National Film Registry '' . Library of Congress . Retrieved 2017 - 02 - 04 . Jump up ^ `` AFI 's 100 Years
... 100 Thrills Nominees '' ( PDF ) . Retrieved 2016 - 08 - 20 . Jump up ^ `` AFI 's 100 Years of Film Scores Nominees '' ( PDF ) . Retrieved 2016 - 08 - 20 .
Jump up ^ `` AFI 's 100 Years ... 100 Cheers '' ( PDF ) . American Film Institute . Retrieved 2016 - 08 - 20 .
</item 17>

<item 18>
The Mother (How I Met Your Mother)
Using Anne Hathaway and Amy Adams as examples , Thomas said that `` We did n't want it to be a big famous star because we did n't want the wider audience to
have associations with whatever actress this would be ... The whole idea is that Ted 's never seen this woman before , so it better feel that way to the
audience '' , similar to how Cobie Smulders being cast as Robin Scherbatsky had `` kept the show alive '' when it began . Bays and Thomas also did not want a
large casting call . They chose Cristin Milioti after seeing her on 30 Rock and Once ; her musical ability was also helpful , as The Mother had been described
as a band member . After competing for the role against at least two others , Milioti filmed her first scene -- for the last episode of season 8 -- having never
watched How I Met Your Mother ; she recalled , `` I had ignorance on my side . So I did n't know what it meant . '' Milioti learned of the character 's
importance only after binge watching the show during the summer .
</item 18>

<item 19>
Harper Valley PTA (film)
He had a stampede of elephants , painted pink , stormed through his house , destroying it . Amzie Strickland as Shirley Thompson , a member of the PTA board who
tends to drink a lot of gin . Though she is allied with Flora and her friends , she is one of four PTA members ( Will , Skeeter and Holly Taylor are the others
) who are spared any retribution from Stella . She was seen as the most sympathetic of the board , as she tended to be more manipulated as opposed to being
manipulative . It was never revealed whether or not she retained her seat on the PTA , but it is presumed that she became more sympathetic towards Stella as she
was seen waving goodbye at Olive as she was being arrested . Bob Hastings as Skeeter Duggan , a member of the PTA board , and the town 's Notary public who is
sympathetic to Stella . He is kidnapped by Dutch and Tex at Flora Simpson Reilly 's orders . Audrey Christie as Flora Simpson - Reilly , The movie 's main
antagonist .
</item 19>

<item 20>
The Black Stallion (film)
In 2002 , it was selected for preservation in the United States National Film Registry by the Library of Congress as being `` culturally , historically , or
aesthetically significant '' . Also , the film is recognized by American Film Institute in these lists : 2001 : AFI 's 100 Years ... 100 Thrills -- Nominated
2005 : AFI 's 100 Years of Film Scores -- Nominated 2006 : AFI 's 100 Years ... 100 Cheers -- # 64 Sequel , prequel and television series ( edit ) The film was
followed in 1983 by a sequel , The Black Stallion Returns , which also starred Reno . There was also a television series called The Adventures of the Black
Stallion which aired from 1990 to 1993 and starred Mickey Rooney and Richard Ian Cox . In 2003 , a 50 - minute prequel called The Young Black Stallion , was
shot and released for IMAX theaters . See also ( edit ) The Black Stallion books References ( edit ) Jump up ^ `` The Black Stallion , Box Office Information ''
. The Numbers .
</item 20>
=== END ITEM id=f2f858cf89091e0c ===
