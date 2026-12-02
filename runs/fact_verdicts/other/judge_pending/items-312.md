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

=== ITEM id=a532a6978781ec97 ===
Gold sentences and facts:
Sentence 0: Pagliacci (] ; literal translation, "Clowns") is an Italian opera in a prologue and two acts, with music and libretto by Ruggero Leoncavallo.
  Fact 0.0: Pagliacci is an Italian opera.
  Fact 0.1: Pagliacci has a prologue and two acts.
  Fact 0.2: Pagliacci has music and libretto by Ruggero Leoncavallo.
  Fact 0.3: The literal translation of Pagliacci is 'Clowns'.
Sentence 1: Suor Angelica (Sister Angelica) is an opera in one act by Giacomo Puccini to an original Italian libretto by Giovacchino Forzano.
  Fact 1.0: Suor Angelica (Sister Angelica) is an opera.
  Fact 1.1: Suor Angelica is in one act.
  Fact 1.2: Suor Angelica is by Giacomo Puccini.
  Fact 1.3: Suor Angelica has an original Italian libretto by Giovacchino Forzano.

Retrieved items:
<item 1>
Bernhard Bötel
His stage repertoire included Belmonte in Wolfgang Amadeus Mozart's "Die Entführung aus dem Serail", Chapelou in Adolphe Adam's "Le postillon de Lonjumeau",
Count Almaviva in Gioachino Rossini's "The Barber of Seville", Daniel in Franz Lehár's "The Merry Widow", the Duke of Mantua in Giuseppe Verdi's "Rigoletto",
Gabriel von Eisenstein in Johann Strauss II's "Die Fledermaus", Indigo in Strauss' "Indigo und die vierzig Räuber", Jeník in Bedřich Smetana's "The Bartered
Bride", Paolino in Domenico Cimarosa's "Il matrimonio segreto", Pâris in Jacques Offenbach's "La belle Hélène", Pietro in Franz von Suppé's "Boccaccio", and
Wilhelm Meister in Ambroise Thomas' "Mignon".
</item 1>

<item 2>
Suor Angelica
Suor Angelica (Sister Angelica) is an opera in one act by Giacomo Puccini to an original Italian libretto by Giovacchino Forzano.

 It is the second opera of the trio of operas known as "Il trittico" ("Triptych").

 It received its world premiere at the Metropolitan Opera on December 14, 1918.
</item 2>

<item 3>
Giovacchino Forzano
Giovacchino Forzano (] ; 19 November 1884 – 28 October 1970) was an Italian playwright, librettist, stage director, and film director.

 A resourceful writer, he authored numerous popular plays and produced opera librettos for most of the major Italian composers of the early twentieth century,
including the librettos for Giacomo Puccini's "Suor Angelica" and "Gianni Schicchi".
</item 3>

<item 4>
Il trittico
Il trittico ("The Triptych") is the title of a collection of three one-act operas, "Il tabarro", "Suor Angelica", and "Gianni Schicchi", by Giacomo Puccini.

 The work received its world premiere at the Metropolitan Opera on 14 December 1918.
</item 4>

<item 5>
Barbara Frittoli
Barbara Frittoli (born 19 April 1967) is an Italian operatic soprano who has sung leading roles in opera houses throughout Europe and in the United States.

 She was born in Milan and graduated from the Milan Conservatory.

 She made her Metropolitan Opera debut in 1995 as Micaela in "Carmen" and has gone on to sing in over 80 performances there including Donna Elvira in "Don
Giovanni", Fiordiligi in "Così fan tutte", Angelica in "Suor Angelica", Desdemona in "Otello", the title role in "Luisa Miller", Amelia in "Simon Boccanegra",
Vitellia in "La clemenza di Tito" and Alicia Ford in "Falstaff".
</item 5>

<item 6>
The Spectre Knight
The Spectre Knight is a one-act "fanciful operetta" with a libretto by James Albery and music by Alfred Cellier.

 It was first performed on 9 February 1878 at the Opera Comique by the Comedy Opera Company as a companion piece to "The Sorcerer".

 The piece continued to run until 23 March 1878 and was revived by the company from 28 May 1878 to 10 August 1878 as a companion piece to "H.M.S. Pinafore".

 The piece had a run in New York in 1880 and was toured in Britain and America.
</item 6>

<item 7>
Lucrezia Borgia (opera)
Lucrezia Borgia is a melodramatic opera in a prologue and two acts by Gaetano Donizetti.

 Felice Romani wrote the Italian libretto after the play "Lucrezia Borgia" by Victor Hugo, in its turn after the legend of Lucrezia Borgia.

 "Lucrezia Borgia" was first performed on 26 December 1833 at La Scala, Milan.
</item 7>

<item 8>
Agrippina (opera)
Agrippina (HWV 6) is an "opera seria" in three acts by George Frideric Handel with a libretto by Cardinal Vincenzo Grimani.

 Composed for the 1709–10 Venice "Carnevale" season, the opera tells the story of Agrippina, the mother of Nero, as she plots the downfall of the Roman Emperor
Claudius and the installation of her son as emperor.

 Grimani's libretto, considered one of the best that Handel set, is an "anti-heroic satirical comedy", full of topical political allusions.

 Some analysts believe that it reflects Grimani's political and diplomatic rivalry with Pope Clement XI.
</item 8>

<item 9>
Jane Henschel
Jane Henschel (born 2 March 1952) is an American operatic mezzo soprano.

 Henschel, who was born in Wisconsin, studied at the University of Southern California, and then pursued further studies in Germany, where she has made her
home.

 Her numerous opera appearances include Baba the Turk in Igor Stravinsky's "The Rake’s Progress" with Glyndebourne Festival Opera, the Saito Kinen Festival
Matsumoto, and the Salzburg festival; Brangäne in Richard Wagner’s "Die Walküre" with Paris Opéra and the Los Angeles Opera; the Principessa in Giacomo
Puccini’s "Suor Angelica" with conductor Riccardo Chailly and the Royal Concertgebouw Orchestra; Blanche de la Force in Francis Poulenc’s "Dialogues des
Carmélites" in Amsterdam; Kostelnicka Buryjovka in Leoš Janáček’s "Jenůfa" under Seiji Ozawa in Japan; and the Kabanicka in Janáček’s "Katya Kabanova" at the
Salzburg Festival among others.
</item 9>

<item 10>
Anna Aglatova
There, in 2006, she sang the role of "Susanna" at the "The Marriage of Figaro" which was performed at the Moscow International Performance Arts Center and was
directed by Tatjana Guerbaca while Teodor Currentzis was its conductor.

 In 2008 she became an All-Russian Festival winner, and next year became "Triumph prize" recipient.
</item 10>

<item 11>
The Consul
The Consul is an opera in three acts with music and libretto by Gian Carlo Menotti, his first full-length opera.
</item 11>

<item 12>
One Act Play (band)
One Act Play is an instrumental rock, post-rock band from Dallas, Texas.

 Heavily influenced by and often compared to bands such as Mogwai, Explosions In The Sky, and The Cancer Conspiracy, One Act Play has been known for their
impassioned and diverse sound, from simple profound elements of post rock to off-the-wall psychedelic/progressive patterns.
</item 12>

<item 13>
Operalia, The World Opera Competition
Operalia, The World Opera Competition is an annual international competition for young opera singers.

 Founded in 1993 by Plácido Domingo, the competition has helped launch the careers of several important artists, such as Joseph Calleja, Giuseppe Filianoti,
Rolando Villazón, José Cura, Joyce DiDonato, Elizabeth Futral, Inva Mula, Ana María Martínez and Sonya Yoncheva.
</item 13>

<item 14>
Norine Burgess
Norine Burgess is a Canadian singer.

 She is a graduate of the University of Calgary and the University of Toronto’s Opera School, mezzo-soprano.

 She received additional training as a member of the Canadian Opera Company (COC) Ensemble where she appeared in Electra, Suor Angelica, Lulu and Der
Rosenkavalier.

 Ms. Burgess also performed Le Nozze di Figaro(Cherubino), Ariadne auf Naxos (Dryad), La Traviata(Flora) and Die Zauberflöte (Second Lady) with the COC.

 Additional operatic successes include Le Nozze di Figaro (Cherubino) and Carmen (Mercedes) with the Vancouver Opera, Fenena in Nabucco with Manitoba Opera,
Albert Herring (Nancy) with the Calgary Opera and many appearances with the Edmonton Opera.
</item 14>

<item 15>
Stiffelio
Stiffelio is an opera in three acts by Giuseppe Verdi, from an Italian libretto by Francesco Maria Piave.

 The origin of this was the novel “Le pasteur d’hommes”, by Émile Souvestre, which was published in 1838.

 This was adapted into the French play "Le pasteur, ou L'évangile et le foyer" by Émile Souvestre and Eugène Bourgeois.

 That was in turn translated into Italian by Gaetano Vestri as "Stifellius"; this formed the basis of Piave's libretto.
</item 15>

<item 16>
Anna Nechaeva
Anna Nechaeva is Russian soprano singer who was born in Saratov and used attend its Conservatory in 1996.

 Later she was offered to perform the role of "Tatiana" in "Eugene Onegin" at the Saint Petersburg Conservatory and by 2003 became a soloist at the Saint
Petersburg Opera where she continued her original role as well as other title roles in Giacomo Puccini's "Gianni Schicchi", Madama Butterfly, and "Suor
Angelica".

 From 2008 to 2011 she became a soloist at the Mikhaylovsky Theatre where she performed roles of "Nedda" in "Pagliacci" and "Rachel" in "The Jews" as well as
the title roles of "Rusalka" and of course "Tatiana" in "Eugene Onegin".

 In 2012, she made her first public appearance with Bolshoi Theatre where she sang in "The Enchantress" portraying "Nastasya" becoming soloist there the same
year.
</item 16>

<item 17>
Pagliacci
Pagliacci (] ; literal translation, "Clowns") is an Italian opera in a prologue and two acts, with music and libretto by Ruggero Leoncavallo.

 It is the only Leoncavallo opera that is still widely performed.

 Opera companies have frequently staged "Pagliacci" with "Cavalleria rusticana" by Mascagni, a double bill known colloquially as 'Cav and Pag'.
</item 17>

<item 18>
Rita Fornia
Rita Fornia (17 July 1878 – 27 October 1922) was an American opera singer.

 She began her career in Europe at the beginning of the 20th century singing coloratura soprano roles.

 Early on in her career her voice darkened and dropped slightly causing her to focus more within the mezzo-soprano repertoire while still singing some soprano
roles.

 She joined the Metropolitan Opera company in 1907 where she performed regularly in mostly supporting roles until her retirement in 1922.

 She is best remembered today for portraying the role of the Abbess in the original production of Puccini's "Suor Angelica" in 1918.
</item 18>

<item 19>
Marie-Josée Lord
Marie-Josée Lord is a Haitian-born Canadian soprano.

 Lord was adopted from Haiti at the age of six and grew up in Lévis.

 She made her professional debut as Liù in Turandot in 2003 at the Opéra de Québec.

 She was particularly noted for her Suor Angelica in 2006.

 Her debut album of arias was released in 2011, becoming one of the Canadian label Atma's best-selling recordings.
</item 19>

<item 20>
Bluebeard's Castle
Bluebeard's Castle (Hungarian: A kékszakállú herceg vára ; literally: "The Blue-Bearded Duke's Castle") is a one-act opera by Hungarian composer Béla Bartók.

 The libretto was written by Béla Balázs, a poet and friend of the composer, and is written in Hungarian, based on the French literary tale "La Barbe bleue" by
Charles Perrault.

 The opera lasts only a little over an hour and there are only two singing characters onstage: Bluebeard ("Kékszakállú "), and his new wife Judith ("Judit " );
the two have just eloped and Judith is coming home to Bluebeard's castle for the first time.
</item 20>
=== END ITEM id=a532a6978781ec97 ===

=== ITEM id=66f3f6ae9e39f435 ===
Gold sentences and facts:
Sentence 0: The uvea is the vascular middle layer of the eye . It is traditionally divided into three areas , from front to back , the :
  Fact 0.0: The uvea is the vascular middle layer of the eye.
  Fact 0.1: The uvea is traditionally divided into three areas.
  Fact 0.2: The three areas of the uvea are divided from front to back.

Retrieved items:
<item 1>
Retina
The optic disc is at right , and the macula lutea is near the centre . The retina is stratified into distinct layers , each containing specific cell types or
cellular compartments that have metabolisms with different nutritional requirements . To satisfy these requirements , the ophthalmic artery bifurcates and
supplies the retina via two distinct vascular networks : the choroidal network , which supplies the choroid and the outer retina , and the retinal network ,
which supplies the retina 's inner layer . Circulatory mechanisms ( edit ) At first glance , one may think that the vertebrate retina is `` wired wrongly '' or
`` badly designed '' ; but in fact , the retina could not function if it were not inverted . The photoreceptor layer must be embedded in the retinal pigment
epithelium ( RPE ) , which performs at least seven vital functions , one of the most obvious being to supply oxygen and other necessary nutrients needed for the
photoreceptors to function . These nutrients include glucose , fatty acids , and retinal .
</item 1>

<item 2>
Retina
In section , the retina is no more than 0.5 mm thick . It has three layers of nerve cells and two of synapses , including the unique ribbon synapse . The optic
nerve carries the ganglion cell axons to the brain , and the blood vessels that supply the retina . The ganglion cells lie innermost in the eye while the
photoreceptive cells lie beyond . Because of this counter-intuitive arrangement , light must first pass through and around the ganglion cells and through the
thickness of the retina , ( including its capillary vessels , not shown ) before reaching the rods and cones . Light is absorbed by the retinal pigment
epithelium or the choroid ( both of which are opaque ) . The white blood cells in the capillaries in front of the photoreceptors can be perceived as tiny bright
moving dots when looking into blue light . This is known as the blue field entoptic phenomenon ( or Scheerer 's phenomenon ) . Between the ganglion cell layer
and the rods and cones there are two layers of neuropils where synaptic contacts are made . The neuropil layers are the outer plexiform layer and the inner
plexiform layer .
</item 2>

<item 3>
Uvea
( The cornea has no adjacent blood vessels and is oxygenated by direct gas exchange with the environment . ) Light absorption : the uvea improves the contrast
of the retinal image by reducing reflected light within the eye ( analogous to the black paint inside a camera ) , and also absorbs outside light transmitted
through the sclera , which is not fully opaque . In addition some uveal regions have special functions of great importance , including secretion of the aqueous
humour by the ciliary processes , control of accommodation ( focus ) by the ciliary body , and optimisation of retinal illumination by the iris 's control over
the pupil . Many of these functions are under the control of the autonomic nervous system . Pharmacology ( edit ) The pupil provides a visible example of the
neural feedback control in the body . This is subserved by a balance between the antagonistic sympathetic and parasympathetic divisions of the autonomic nervous
system . Informal pharmacological experiments have been performed on the pupil for centuries , since the pupil is readily visible , and its size can be readily
altered by applying drugs -- even crude plant extracts -- to the cornea .
</item 3>

<item 4>
Retina
The layers and anatomical correlation are as follows : OCT scan of the macular area of a retina at 800 nm , axial resolution 3 μm From innermost to outermost ,
the layers identifiable by OCT are as follows : # OCT Layer / Conventional Label Anatomical Correlate Reflectivity on OCT Specific anatomical boundaries ?
Additional references Posterior cortical vitreous Posterior cortical vitreous Hyper - reflective Yes Preretinal space In eyes where the vitreous has fully or
partially detached from the retina , this is the space created between the posterior cortical vitreous face and the internal limiting membrane of the retina .
Hypo - reflective Internal limiting membrane ( ILM ) Formed by Müller cell endfeet ( unclear if it can be observed on OCT ) Hyper - reflective No Nerve fiber
layer ( NFL ) Ganglion cell axons travelling towards the optic nerve Ganglion cell layer ( GCL ) Ganglion cell bodies ( and some displaced amacrine cells ) Hypo
- reflective 5 Inner plexiform layer ( IPL ) Synapses between bipolar , amacrine and ganglion cells Hyper - reflective 6 Inner nuclear layer ( INL ) a )
Horizontal ,
</item 4>

<item 5>
Retina
Inner nuclear layer -- contains the nuclei and surrounding cell bodies ( perikarya ) of the amacrine cells , bipolar cells , and horizontal cells . Outer
plexiform layer -- projections of rods and cones ending in the rod spherule and cone pedicle , respectively . These make synapses with dendrites of bipolar
cells . In the macular region , this is known as the Fiber layer of Henle . Outer nuclear layer -- cell bodies of rods and cones . External limiting membrane --
layer that separates the inner segment portions of the photoreceptors from their cell nucleus . Layer of rods and cones -- layer of rod cells and cone cells .
Retinal pigment epithelium -- single layer of cuboidal cells ( with extrusions not shown in diagram ) . This is closest to the choroid . These layers can be
grouped into 4 main processing stages : photoreception ; transmission to bipolar cells ; transmission to ganglion cells , which also contain photoreceptors ,
the photosensitive ganglion cells ; and transmission along the optic nerve . At each synaptic stage there are also laterally connecting horizontal and amacrine
cells .
</item 5>

<item 6>
Uvea
Uvea - wikipedia Uvea Jump to : navigation , search For the Pacific island and chiefdom in Wallis and Futuna , see Wallis ( island ) and Uvea ( Wallis and
Futuna ) . For the Pacific commune and island in New Caledonia , see Ouvéa and Ouvéa Island . This article needs additional citations for verification . Please
help improve this article by adding citations to reliable sources . Unsourced material may be challenged and removed . ( February 2014 ) ( Learn how and when to
remove this template message ) Uvea Horizontal section of the eyeball . The constituents of the uvea follow : iris labeled at top , ciliary body labeled at
upper right , and choroid labeled at center right . ) Details Identifiers Latin tunica vasculosa bulbi MeSH D014602 TA A15. 2.03. 001 FMA 58103 Anatomical
terminology ( edit on Wikidata ) The uvea ( / ˈjuːvɪə / ) ( Lat .
</item 6>

<item 7>
Retina
The optics of the eye create a focused two - dimentional image of the visual world on the retina , which translates that image into electrical neural impulses
to the brain to create visual perception , the retina serving much the same function as film or a CCD in a camera . The retina consists of several layers of
neurons interconnected by synapses . The neural retina refers to the three layers of neural cells ( photo receptor cells , bipolar cells , and ganglion cells )
within the retina , which in its entirety comprises ten distinct layers , including an outer layer of pigmented epithelial cells . The only neural cells that
are directly sensitive to light are the photoreceptor cells , which are of two types : rods and cones . Rods function mainly in dim light and provide black -
and - white vision while cones are responsible for the perception of colour . A third type of photoreceptor , the photosensitive ganglion cells , is important
for entrainment and reflexive responses to the brightness of light . Light striking the retina initiates a cascade of chemical and electrical events that
ultimately trigger nerve impulses that are sent to various visual centres of the brain through the fibres of the optic nerve .
</item 7>

<item 8>
Uvea
M cell , K cell , Muller glia Other Macula Perifoveal area Parafoveal area Fovea Foveal avascular zone Foveola Optic disc Optic cup Ora serrata Anatomical
regions of the eye Anterior segment Adnexa Fibrous tunic Anterior chamber Aqueous humour Iris Posterior chamber Ciliary body Lens Capsule of lens Zonule of Zinn
Posterior segment Vitreous chamber Vitreous body Retina Choroid Other Keratocytes Ocular immune system Optical coherence tomography Eye care professional Eye
disease Refractive error Accommodation Physiological Optics Visual perception Retrieved from `` https://en.wikipedia.org/w/index.
</item 8>

<item 9>
Uvea
com ( hide ) Anatomy of the globe of the human eye Fibrous tunic ( outer ) Sclera Episcleral layer Schlemm 's canal Trabecular meshwork Cornea Limbus layers
Epithelium Bowman 's Stroma Dua 's layer Descemet 's Endothelium Uvea / vascular tunic ( middle ) Choroid Capillary lamina of choroid Bruch 's membrane Sattler
's layer Ciliary body Ciliary processes Ciliary muscle Pars plicata Pars plana Iris Stroma Pupil Iris dilator muscle Iris sphincter muscle Retina ( inner )
Layers Inner limiting membrane Nerve fiber layer Ganglion cell layer Inner plexiform layer Inner nuclear layer Outer plexiform layer Outer nuclear layer
External limiting membrane Layer of rods and cones Retinal pigment epithelium Cells Photoreceptor cells ( Cone cell , Rod cell ) → ( Horizontal cell ) → Bipolar
cell → ( Amacrine cell ) → Retina ganglion cell ( Midget cell , Parasol cell , Bistratified cell , Giant retina ganglion cells , Photosensitive ganglion cell )
→ Diencephalon : P cell , M cell , K cell ,
</item 9>

<item 10>
Uvea
uva , grape ) , also called the uveal layer , uveal coat , uveal tract , or vascular tunic , is the pigmented middle of the three concentric layers that make up
an eye . The name is possibly a reference to its reddish - blue or almost black colour , wrinkled appearance and grape - like size and shape when stripped
intact from a cadaveric eye . Its use as a technical term in anatomy and ophthalmology is relatively modern . Contents ( hide ) 1 Structure 1.1 Regions 2
Function 3 Pharmacology 4 Immunology 5 Clinical significance 6 References 7 External links Structure ( edit ) Regions ( edit ) The uvea is the vascular middle
layer of the eye . It is traditionally divided into three areas , from front to back , the : Iris Ciliary body Choroid Function ( edit ) The prime functions of
the uveal tract as a unit are : Nutrition and gas exchange : uveal vessels directly perfuse the ciliary body and iris , to support their metabolic needs , and
indirectly supply diffusible nutrients to the outer retina , sclera , and lens , which lack any intrinsic blood supply .
</item 10>
=== END ITEM id=66f3f6ae9e39f435 ===

=== ITEM id=abb3cf8a4f1d11ed ===
Gold sentences and facts:
Sentence 0:  After the Blackhawks jumped to an early 4–1 lead in the first game of the series, Mario Lemieux and the Penguins came back to win the game, sweep the series in four games, and win their second consecutive and second overall Stanley Cup.
  Fact 0.0: The Blackhawks jumped to an early 4–1 lead in the first game of the series.
  Fact 0.1: Mario Lemieux and the Penguins came back to win the first game of the series.
  Fact 0.2: Mario Lemieux and the Penguins swept the series in four games.
  Fact 0.3: The Penguins won their second consecutive Stanley Cup.
  Fact 0.4: The Penguins won their second overall Stanley Cup.
Sentence 1: Mario Lemieux, OC, CQ ( ; ] ; born October 5, 1965) is a Canadian former professional ice hockey player and current owner of the Pittsburgh Penguins team.
  Fact 1.0: Mario Lemieux was born on October 5, 1965.
  Fact 1.1: Mario Lemieux has the honorifics OC and CQ.
  Fact 1.2: Mario Lemieux is a Canadian.
  Fact 1.3: Mario Lemieux is a former professional ice hockey player.
  Fact 1.4: Mario Lemieux is the current owner of the Pittsburgh Penguins team.

Retrieved items:
<item 1>
Mario Lemieux
Mario Lemieux, OC, CQ ( ; ] ; born October 5, 1965) is a Canadian former professional ice hockey player and current owner of the Pittsburgh Penguins team.

 He played parts of 17 seasons in the National Hockey League's (NHL) with the Pittsburgh Penguins, between 1984 and 2006.

 Dubbed "The Magnificent One" or "Le Magnifique" (as well as "Super Mario"), he is widely acknowledged to have been one of the best players of all time.

 He is the only player to score one goal in each of the five possible situations in a single NHL game, a feat he accomplished in 1988.

 A gifted playmaker and fast skater despite his large size, Lemieux often beat defencemen with fakes and dekes.
</item 1>

<item 2>
1983 Stanley Cup Finals
The 1983 Stanley Cup Finals was contested by the Edmonton Oilers in their first-ever Finals appearance and the defending champion New York Islanders, in their
fourth, and fourth consecutive, Finals appearance.

 The Islanders would win the best-of-seven series four games to none, to win their fourth-straight and fourth-overall Stanley Cup.

 It was also the fourth straight Finals of post-1967 expansion teams, and the first involving a former World Hockey Association (WHA) team.

 This is also the most recent time that a defending Stanley Cup champion has won the cup four years in a row, and also the first (and, to date, only) time a
North American professional sports team has won four consecutive titles in any league competition with more than twenty teams.

 Since 1983, no professional sports team on the continent has managed to win four straight championships and no NHL team has won more than two consecutive
championships (most recently the Pittsburgh Penguins in and ).
</item 2>

<item 3>
1984 Stanley Cup Finals
The 1984 Stanley Cup Final was held between the Edmonton Oilers and the then-defending champion New York Islanders.

 The Islanders had swept the Oilers in four straight games to win the Cup.

 In 1984, the Islanders were seeking their fifth consecutive Stanley Cup championship, but the upstart Oilers would win the best-of-seven series four games to
one to win their first Stanley Cup, becoming the third post-1967 expansion team and first former World Hockey Association team to win the Cup, and also the
first team based west of Chicago to win the Cup since the WCHL's Victoria Cougars became the last non-NHL team to win it in .

 It was also the fifth straight Finals of teams that joined the NHL in 1967 or later and a rematch of the 1983 Finals—a Stanley Cup Finals rematch would not
happen again until the Finals.

 s of 2017 , the Islanders' four consecutive Cup wins (, , , 1983) and their appearance in the 1984 Cup Finals is an NHL record of 19 consecutive playoff series
wins that currently stands unbroken.
</item 3>

<item 4>
1998 Stanley Cup Finals
The 1998 Stanley Cup Finals was the championship series of the National Hockey League's (NHL) 1997–1998 season, and the culmination of the 1998 Stanley Cup
playoffs.

 It was contested by the Western Conference champion and defending Stanley Cup champion Detroit Red Wings and the Eastern Conference champion Washington
Capitals.

 It was the 105th year of the Stanley Cup being contested.

 The series was the Capitals' first appearance in a Stanley Cup Final since the franchise's inception in 1974.

 The Red Wings won the series for the second year in a row, four games to none.

 It was the Wings' ninth Stanley Cup, and the most recent time when a Finals concluded with a sweep (as of 2017).

 This was also the last time until that a Stanley Cup Finals ended after an NBA Finals in the same season had concluded.
</item 4>

<item 5>
Magnus Johansson was a Swedish defender, 1992 Olympian and one-cap international; Ivan Toplak was a Yugoslav player and manager with one cap. Canadian Ostap
Steckiw scored on his sole international appearance and served in the Ukrainian Insurgent Army. Finnish Esko Malm played for and managed Haka and led Finland.
Hungarian Lippo Hertzka coached Real Madrid to its first unbeaten La Liga title and won two Portuguese titles with Benfica. Spanish player José
</item 5>

<item 6>
The 2015 Macedonian Supercup ended 1–1 after extra time; Vardar beat Rabotnički 4–3 on penalties. American defenseman Zach Bogosian, drafted third overall in
2008, played for Buffalo and represented the U.S. in 2009. Davos’s Vaillant Arena hosts HC Davos and the annual Spengler Cup, founded in 1923. The 1992 final:
Canada defeated Färjestad
</item 6>

<item 7>
1992 Stanley Cup Finals
The 1992 Stanley Cup Finals NHL championship series was contested by the Prince of Wales Conference and defending Stanley Cup champion Pittsburgh Penguins and
the Clarence Campbell Conference champion Chicago Blackhawks.

 The Blackhawks were appearing in their first Finals since .

 After the Blackhawks jumped to an early 4–1 lead in the first game of the series, Mario Lemieux and the Penguins came back to win the game, sweep the series in
four games, and win their second consecutive and second overall Stanley Cup.

 It was the 99th year of the Stanley Cup, and the first to extend into the month of June.

 It was the last final for Chicago Stadium as it closed in 1994.
</item 7>

<item 8>
Barry Ackerley
Barry Allen Ackerley (April 15, 1934 – March 21, 2011) was an American businessman.

 He was the former Chairman and CEO of the Ackerley Group media company.

 He was the owner of the Seattle SuperSonics basketball franchise from 1983 to 2001.

 Ackerley died on March 21, 2011, two days after suffering a stroke.
</item 8>

<item 9>
The material surveys hockey history and milestones: the NHL formed in 1917 after the NHA’s collapse and became the Stanley Cup’s sole major-league competitor.
Montreal Canadiens, founded in 1909, have won a record 24 Cups. Finals highlights include Montreal’s 1931 repeat; Islanders’ 1983 fourth straight title,
followed by Edmonton’s first Cup in 1984; Pittsburgh’s 1992 sweep; and Detroit’s 1998 sweep of Washington. Mario Lemieux starred
</item 9>

<item 10>
The entries profile NFL/CFL players, coaches, executives, and records. Jim O’Brien won Super Bowl V for Baltimore with a last-second field goal; Marc Mueller
coaches Calgary, and Johnny Bright and George Reed are CFL legends. Damon Allen retired with 72,381 passing yards. The NFL’s seven-member 2,000-yard club began
with O.J. Simpson; Eric Dickerson holds the record (2,105). Philadelphia’s 2010 “Miracle at the New Meadowlands”
</item 10>

<item 11>
Gordon Haidy
Gordon Adam "Gord" Haidy (April 11, 1928 – October 6, 2004) was a professional ice hockey player who played right wing, shooting right.

 He was born in Windsor, Ontario.

 Gordon played only one game, in the semi-finals, for the Stanley Cup champion Detroit Red Wings in 1950.

 Haidy's name was not included on the Stanley Cup, because he was not a regular member of the Red Wings.

 He did qualify to be on the cup, however, so the NHL credits him with winning one Stanley Cup.

 Haidy never played another game in the NHL but played for several more years in the minors and at the senior hockey level for the Ontario Hockey League.

 Haidy is one of only three players who played their only NHL game in the playoffs for a Stanley Cup winning team (See Doug McKay, Chris Hayes).

 Haidy and his teammate Doug McKay accomplished the same feat of the winning both the Calder Cup and Stanley Cup in the same season.
</item 11>

<item 12>
Mike Babcock
Michael "Mike" Babcock Jr. (born April 29, 1963) is a Canadian professional ice hockey head coach, currently serving as head coach of the Toronto Maple Leafs of
the National Hockey League (NHL).

 He previously spent 10 seasons as head coach of the Detroit Red Wings, winning the Stanley Cup with them in 2008 and helping them to the Stanley Cup Playoffs
every year during his tenure.

 He holds the record as the coach with the most wins in Red Wings history, surpassing that of Jack Adams.

 He has also served as head coach of the Mighty Ducks of Anaheim, whom he helped to the 2003 Stanley Cup Finals.
</item 12>

<item 13>
1917–18 Toronto Hockey Club season
The 1917–18 Toronto Hockey Club season was the first season of the new "Toronto" franchise in the newly organized National Hockey League (NHL).

 The team was intended as a 'temporary' franchise, operating without an official club nickname (the press would dub them the "Blue Shirts" or "Torontos", and in
1948 the NHL would engrave "Toronto Arenas" on the Stanley Cup as the 1917–18 winner) and without a formal organization separate from the Toronto Arena Company
that managed the Arena Gardens.

 Despite this, the team came together to win the first NHL Championship, competing against existing teams that had transferred directly from the National Hockey
Association (NHA).

 Toronto would go on to win the Stanley Cup by defeating the Pacific Coast Hockey Association champion Vancouver Millionaires – the first Stanley Cup for an NHL
team and the second Cup for a Toronto team after the Toronto Blueshirts' victory in the 1913–14 season of the NHA.
</item 13>

<item 14>
1984 Stanley Cup Finals
This would be the second of eight consecutive Finals contested by a team from Alberta (the Oilers appeared in six, the Calgary Flames in two), and the first of
five consecutive Finals to end with the Cup presentation on Alberta ice (the Oilers won four times, the Montreal Canadiens one).
</item 14>

<item 15>
Barry Ackerley headed Ackerley Group and owned the Seattle SuperSonics (1983–2001); he died after a stroke in 2011. Al Carter was an award-winning
Texas/Oklahoma sportswriter. André Laguerre led Sports Illustrated (1960–74) and introduced its Swimsuit Issue. Dick “Scoop” Gordon was a longtime sports
journalist. Cork fiddler John Murphy learned from his father. Galveston gang leader Johnny Jack N
</item 15>

<item 16>
History of the National Hockey League
The history of the National Hockey League begins with the end of its predecessor league, the National Hockey Association (NHA), in 1917.

 After unsuccessfully attempting to resolve disputes with Eddie Livingstone, owner of the Toronto Blueshirts, executives of the three other NHA franchises
suspended the NHA, and formed the National Hockey League (NHL), replacing the Livingstone team with a temporary team in Toronto, the Arenas.

 The NHL's first quarter-century saw the league compete against two rival major leagues—the Pacific Coast Hockey Association and Western Canada Hockey
League—for players and the Stanley Cup.

 The NHL first expanded into the United States in 1924 with the founding of the Boston Bruins, and by 1926 consisted of ten teams in Ontario, Quebec, the Great
Lakes region, and the Northeastern United States.

 At the same time, the NHL emerged as the only major league and the sole competitor for the Stanley Cup; in 1947, the NHL completed a deal with the Stanley Cup
trustees to gain full control of the Cup.

 The NHL's footprint spread across Canada as Foster Hewitt's radio broadcasts were heard coast-to-coast starting in 1933.
</item 16>

<item 17>
1998 Stanley Cup Finals
Detroit coach Scotty Bowman won his eighth Stanley Cup in that capacity (having previously done so with the Montreal Canadiens in , , , , and , the Pittsburgh
Penguins in , and the Wings the previous year), tying him with former Canadiens coach Toe Blake for the record of most Cups won by a coach (which he would break
when he helped the Red Wings win the 2002 Cup).
</item 17>

<item 18>
1992 Spengler Cup
The 1992 Spengler Cup was held in Davos, Switzerland, between December 26, 1992, and December 31, 1992.

 All matches were played at HC Davos's home arena, Eisstadion Davos.

 The final was won 6-5 by Team Canada over Färjestad BK.
</item 18>

<item 19>
List of Montreal Canadiens seasons
The Montreal Canadiens (French: "Les Canadiens de Montréal" ) are a professional ice hockey team based in Montreal, Quebec.

 They are members of the Atlantic Division in the Eastern Conference of the National Hockey League (NHL) and are one of the Original Six teams of the league.

 The club is officially known as "le Club de hockey Canadien ".

 Founded in 1909, they have played a total of 107 seasons, 8 with the National Hockey Association (NHA) and 99 with the NHA's successor, the NHL.

 They are the only club to have played every season for both leagues and the only active NHL team to pre-date the founding of that league.

 They have won the Stanley Cup 24 times, once under the NHA and 23 times since the founding of the NHL, and have also won 11 O'Brien Cup titles, 24 division
championships, and 8 conference championships.

 Overall they have the most games played, most wins, most ties, most points, highest points percentage, most years in the playoffs, most division championships,
and most Stanley Cup championships of any team in the NHL.
</item 19>

<item 20>
1931 Stanley Cup Finals
The 1931 Stanley Cup Finals was played between the Montreal Canadiens and the Chicago Black Hawks, making their first Stanley Cup Finals appearance.

 The Canadiens, defending champions, won the series to become the second NHL team to repeat as champion.

 Former player and now coach, Chicago's Dick Irvin, made his Finals coaching debut against the team he would later coach to three Stanley Cup titles.
</item 20>
=== END ITEM id=abb3cf8a4f1d11ed ===

=== ITEM id=c63cdfaee1d7e8c6 ===
Gold sentences and facts:
Sentence 0: The Earth 's magnetic field serves to deflect most of the solar wind , whose charged particles would otherwise strip away the ozone layer that protects the Earth from harmful ultraviolet radiation . One stripping mechanism is for gas to be caught in bubbles of magnetic field , which are ripped off by solar winds . Calculations of the loss of carbon dioxide from the atmosphere of Mars , resulting from scavenging of ions by the solar wind , indicate that the dissipation of the magnetic field of Mars caused a near total loss of its atmosphere .
  Fact 0.0: The Earth's magnetic field serves to deflect most of the solar wind.
  Fact 0.1: The solar wind's charged particles would otherwise strip away the ozone layer.
  Fact 0.2: The ozone layer protects the Earth from harmful ultraviolet radiation.
  Fact 0.3: One stripping mechanism is for gas to be caught in bubbles of magnetic field.
  Fact 0.4: The bubbles of magnetic field are ripped off by solar winds.
  Fact 0.5: Calculations of the loss of carbon dioxide from the atmosphere of Mars result from scavenging of ions by the solar wind.
  Fact 0.6: The calculations indicate that the dissipation of the magnetic field of Mars caused a near total loss of the atmosphere of Mars.

Retrieved items:
<item 1>
Earth's magnetic field
1.1 Radial dependence 6.3. 2 Global models 7 Biomagnetism 8 See also 9 References 10 Further reading 11 External links Importance ( edit ) The Earth 's magnetic
field serves to deflect most of the solar wind , whose charged particles would otherwise strip away the ozone layer that protects the Earth from harmful
ultraviolet radiation . One stripping mechanism is for gas to be caught in bubbles of magnetic field , which are ripped off by solar winds . Calculations of the
loss of carbon dioxide from the atmosphere of Mars , resulting from scavenging of ions by the solar wind , indicate that the dissipation of the magnetic field
of Mars caused a near total loss of its atmosphere . The study of past magnetic field of the Earth is known as paleomagnetism . The polarity of the Earth 's
magnetic field is recorded in igneous rocks , and reversals of the field are thus detectable as `` stripes '' centered on mid-ocean ridges where the sea floor
is spreading , while the stability of the geomagnetic poles between reversals has allowed paleomagnetists to track the past motion of continents .
</item 1>

<item 2>
Earth's magnetic field
; Chambodut , A. ; Chernova , T.A. ; Chulliat , A. ; Golovkov , V.P. ; Hamilton , B. ; Hamoudi , M. ; Holme , R. ; Hulot , G. ; Kuang , W. ; Langlais , B. ;
Lesur , V. ; Lowes , F.J. ; Lühr , H. ; Macmillan , S. ; Mandea , M. ; McLean , S. ; Manoj , C. ; Menvielle , M. ; Michaelis , I. ; Olsen , N. ; Rauberg , J. ;
Rother , M. ; Sabaka , T.J. ; Tangborn , A. ; Tøffner - Clausen , L. ; Thébault , E. ; Thomson , A.W.P. ; Wardinski , I. ; Wei , Z. ; Zvereva , T.I. ( December
2010 ) . `` International Geomagnetic Reference Field : the eleventh generation '' . Geophysical Journal International .
</item 2>

<item 3>
Earth's magnetic field
II '' . Physics of Plasmas. 2 ( 5 ) : 1421 -- 1431 . Bibcode : 1995PhPl ... 2.1421 K . doi : 10.1063 / 1.871485 . Jump up ^ Glatzmaier , Gary A. ; Roberts ,
Paul H. ( 1995 ) . `` A three - dimensional convective dynamo solution with rotating and finitely conducting inner core and mantle '' . Physics of the Earth and
Planetary Interiors. 91 ( 1 -- 3 ) : 63 -- 75 . Bibcode : 1995PEPI ... 91 ... 63G . doi : 10.1016 / 0031 - 9201 ( 95 ) 03049 - 3 . Jump up ^ Stepišnik , Janez (
2006 ) . `` Spectroscopy : NMR down to Earth '' . Nature . 439 ( 7078 ) : 799 -- 801 . Bibcode : 2006Natur. 439 ... 799S .
</item 3>

<item 4>
Earth's magnetic field
The pattern of flow is organized by the rotation of the Earth and the presence of the solid inner core . The mechanism by which the Earth generates a magnetic
field is known as a dynamo . The magnetic field is generated by a feedback loop : current loops generate magnetic fields ( Ampère 's circuital law ) ; a
changing magnetic field generates an electric field ( Faraday 's law ) ; and the electric and magnetic fields exert a force on the charges that are flowing in
currents ( the Lorentz force ) .
</item 4>

<item 5>
Earth's magnetic field
It extends several tens of thousands of kilometers into space , protecting the Earth from the charged particles of the solar wind and cosmic rays that would
otherwise strip away the upper atmosphere , including the ozone layer that protects the Earth from harmful ultraviolet radiation . Contents ( hide ) 1
Importance 2 Main characteristics 2.1 Description 2.1. 1 Intensity 2.1. 2 Inclination 2.1. 3 Declination 2.2 Geographical variation 2.3 Dipolar approximation
2.4 Magnetic poles 3 Magnetosphere 4 Time dependence 4.1 Short - term variations 4.2 Secular variation 4.3 Magnetic field reversals 4.4 Earliest appearance 4.5
Future 5 Physical origin 5.1 Earth 's core and the geodynamo 5.1. 1 Numerical models 5.2 Currents in the ionosphere and magnetosphere 6 Measurement and analysis
6.1 Detection 6.2 Crustal magnetic anomalies 6.3 Statistical models 6.3. 1 Spherical harmonics 6.3. 1.1 Radial dependence 6.3.
</item 5>

<item 6>
Earth's magnetic field
Journal of Geophysical Research . 85 : 3523 . Bibcode : 1980JGR ... 85.3523 M . doi : 10.1029 / JB085iB07p03523 . Jump up ^ Usui , Yoichi ; Tarduno , John A. ;
Watkeys , Michael ; Hofmann , Axel ; Cottrell , Rory D. ( 2009 ) . `` Evidence for a 3.45 - billion - year - old magnetic remanence : Hints of an ancient
geodynamo from conglomerates of South Africa '' . Geochemistry Geophysics Geosystems. 10 ( 9 ) . Bibcode : 2009GGG ... 1009Z07U . doi : 10.1029 / 2009GC002496 .
Jump up ^ Tarduno , J.A. ; Cottrell , R.D. ; Watkeys , M.K. ; Hofmann , A. ; Doubrovine , P.V. ; Mamajek , E.E. ; Liu , D. ; Sibeck , D.G.
</item 6>

<item 7>
Earth's magnetic field
Astronomy and Geophysics. 43 ( 3 ) : 3.09 -- 3.15 . Bibcode : 2002A&G ... 43c ... 9W . doi : 10.1046 / j. 1468 - 4004.2002. 43309. x . Jump up ^ Jordan , T.H. (
1979 ) . `` Structural Geology of the Earth 's Interior '' . Proceedings of the National Academy of Sciences . 76 ( 9 ) : 4192 -- 4200 . Bibcode : 1979PNAS ...
76.4192 J . doi : 10.1073 / pnas. 76.9. 4192 . PMC 411539 . PMID 16592703 . Jump up ^ European Synchrotron Radiation Facility ( 25 April 2013 ) . `` Earth 's
Center Is 1,000 Degrees Hotter Than Previously Thought , Synchrotron X-Ray Experiment Shows '' . ScienceDaily . Retrieved 21 October 2013 .
</item 7>

<item 8>
Earth's magnetic field
( 2008 ) . Discovering the Essential Universe ( Fourth ed . ) . W.H. Freeman . ISBN 978 - 1 - 4292 - 1797 - 2 . Herndon , J.M. ( 1996 - 01 - 23 ) . ``
Substructure of the inner core of the Earth '' . PNAS. 93 ( 2 ) : 646 -- 648 . Bibcode : 1996PNAS ... 93 ... 646H . doi : 10.1073 / pnas. 93.2. 646 . PMC 40105
. PMID 11607625 . Hollenbach , D.F. ; Herndon , J.M. ( 2001 - 09 - 25 ) . `` Deep - Earth reactor : Nuclear fission , helium , and the geomagnetic field '' .
PNAS. 98 ( 20 ) : 11085 -- 90 . Bibcode : 2001PNAS ... 9811085H . doi : 10.1073 / pnas. 201393998 .
</item 8>

<item 9>
Earth's magnetic field
Earth 's magnetic field - wikipedia Earth 's magnetic field Jump to : navigation , search Computer simulation of the Earth 's field in a period of normal
polarity between reversals . The lines represent magnetic field lines , blue when the field points towards the center and yellow when away . The rotation axis
of the Earth is centered and vertical . The dense clusters of lines are within the Earth 's core . Earth 's magnetic field , is also known as the geomagnetic
field , is the magnetic field that extends from the Earth 's interior out into space , where it meets the solar wind , a stream of charged particles emanating
from the Sun . Its magnitude at the Earth 's surface ranges from 25 to 65 microteslas ( 0.25 to 0.65 gauss ) . Roughly speaking it is the field of a magnetic
dipole currently tilted at an angle of about 11 degrees with respect to Earth 's rotational axis , as if there were a bar magnet placed at that angle at the
center of the Earth .
</item 9>

<item 10>
Earth's magnetic field
Essentials of college physics . USA : Cengage Learning . p. 493 . ISBN 0 - 495 - 10619 - 4 . Jump up ^ Emiliani , Cesare ( 1992 ) . Planet Earth : Cosmology ,
Geology , and the Evolution of Life and Environment . UK : Cambridge University Press . p. 228 . ISBN 0 - 521 - 40949 - 7 . Jump up ^ Manners , Joy ( 2000 ) .
Static Fields and Potentials . USA : CRC Press . p. 148 . ISBN 0 - 7503 - 0718 - 8 . Jump up ^ Nave , Carl R. ( 2010 ) . `` Bar Magnet '' . Hyperphysics . Dept.
of Physics and Astronomy , Georgia State Univ . Retrieved 2011 - 04 - 10 . Jump up ^ Campbell , Wallace A. ( 1996 ) . `` '' Magnetic '' pole locations on global
charts are incorrect `` . Eos , Transactions American Geophysical Union . 77 ( 36 ) : 345 .
</item 10>

<item 11>
Earth's magnetic field
Our Magnetic Earth : The Science of Geomagnetism . University of Chicago Press . ISBN 0 - 226 - 52050 - 1 . Merrill , Ronald T. ; McElhinny , Michael W. ;
McFadden , Phillip L. ( 1996 ) . The magnetic field of the earth : paleomagnetism , the core , and the deep mantle . Academic Press . ISBN 978 - 0 - 12 - 491246
- 5 . `` Temperature of the Earth 's core '' . NEWTON Ask a Scientist. 1999 . Tauxe , Lisa ( 1998 ) . Paleomagnetic Principles and Practice . Kluwer . ISBN 0 -
7923 - 5258 - 0 . Towle , J.N. ( 1984 ) . `` The Anomalous Geomagnetic Variation Field and Geoelectric Structure Associated with the Mesa Butte Fault System ,
Arizona '' . Geological Society of America Bulletin . 9 ( 2 ) : 221 -- 225 .
</item 11>

<item 12>
Earth's magnetic field
; Liu , D. ; Sibeck , D.G. ; Neukirch , L.P. ; Usui , Y. ( 4 March 2010 ) . `` Geodynamo , Solar Wind , and Magnetopause 3.4 to 3.45 Billion Years Ago '' .
Science . 327 ( 5970 ) : 1238 -- 1240 . Bibcode : 2010Sci ... 327.1238 T . doi : 10.1126 / science. 1183445 . PMID 20203044 . Jump up ^ Lovett , Richard A. (
December 24 , 2009 ) . `` North Magnetic Pole Moving Due to Core Flux '' . Jump up ^ `` How does the Earth 's core generate a magnetic field ? '' . USGS FAQs .
United States Geological Survey . Retrieved 21 October 2013 . ^ Jump up to : Weiss , Nigel ( 2002 ) . `` Dynamos in planets , stars and galaxies '' . Astronomy
and Geophysics.
</item 12>

<item 13>
Earth's magnetic field
Currents in the ionosphere and magnetosphere ( edit ) Electric currents induced in the ionosphere generate magnetic fields ( ionospheric dynamo region ) . Such
a field is always generated near where the atmosphere is closest to the Sun , causing daily alterations that can deflect surface magnetic fields by as much as
one degree . Typical daily variations of field strength are about 25 nanoteslas ( nT ) ( one part in 2000 ) , with variations over a few seconds of typically
around 1 nT ( one part in 50,000 ) . Measurement and analysis ( edit ) Detection ( edit ) The Earth 's magnetic field strength was measured by Carl Friedrich
Gauss in 1832 and has been repeatedly measured since then , showing a relative decay of about 10 % over the last 150 years . The Magsat satellite and later
satellites have used 3 - axis vector magnetometers to probe the 3 - D structure of the Earth 's magnetic field . The later Ørsted satellite allowed a comparison
indicating a dynamic geodynamo in action that appears to be giving rise to an alternate pole under the Atlantic Ocean west of S. Africa .
</item 13>

<item 14>
Earth's magnetic field
However the process is complex , and computer models that reproduce some of its features have only been developed in the last few decades . Earth 's core and
the geodynamo ( edit ) A schematic illustrating the relationship between motion of conducting fluid , organized into rolls by the Coriolis force , and the
magnetic field the motion generates . The Earth and most of the planets in the Solar System , as well as the Sun and other stars , all generate magnetic fields
through the motion of electrically conducting fluids . The Earth 's field originates in its core . This is a region of iron alloys extending to about 3400 km (
the radius of the Earth is 6370 km ) . It is divided into a solid inner core , with a radius of 1220 km , and a liquid outer core . The motion of the liquid in
the outer core is driven by heat flow from the inner core , which is about 6,000 K ( 5,730 ° C ; 10,340 ° F ) , to the core - mantle boundary , which is about
3,800 K ( 3,530 ° C ; 6,380 ° F ) .
</item 14>

<item 15>
Earth's magnetic field
doi : 10.1073 / pnas. 201393998 . PMC 58687 . PMID 11562483 . Love , Jeffrey J. ( 2008 ) . `` Magnetic monitoring of Earth and space '' ( PDF ) . Physics Today
. 61 ( 2 ) : 31 -- 37 . Bibcode : 2008PhT ... 61b ... 31H . doi : 10.1063 / 1.2883907 . Luhmann , J.G. ; Johnson , R.E. ; Zhang , M.H.G. ( 1992 ) . ``
Evolutionary impact of sputtering of the Martian atmosphere by O pickup ions '' . Geophysical Research Letters. 19 ( 21 ) : 2151 -- 2154 . Bibcode : 1992GeoRL
... 19.2151 L . doi : 10.1029 / 92GL02485 . Merrill , Ronald T. ( 2010 ) . Our Magnetic Earth : The Science of Geomagnetism . University of Chicago Press .
</item 15>

<item 16>
Earth's magnetic field
This buoyancy is enhanced by chemical separation : As the core cools , some of the molten iron solidifies and is plated to the inner core . In the process ,
lighter elements are left behind in the fluid , making it lighter . This is called compositional convection . A Coriolis effect , caused by the overall
planetary rotation , tends to organize the flow into rolls aligned along the north - south polar axis . A dynamo can amplify a magnetic field , but it needs a
`` seed '' field to get it started . For the Earth , this could have been an external magnetic field . Early in its history the Sun went through a T - Tauri
phase in which the solar wind would have had a magnetic field orders of magnitude larger than the present solar wind . However , much of the field may have been
screened out by the Earth 's mantle . An alternative source is currents in the core - mantle boundary driven by chemical reactions or variations in thermal or
electric conductivity . Such effects may still provide a small bias that are part of the boundary conditions for the geodynamo .
</item 16>

<item 17>
Earth's magnetic field
Reversals also provide the basis for magnetostratigraphy , a way of dating rocks and sediments . The field also magnetizes the crust , and magnetic anomalies
can be used to search for deposits of metal ores . Humans have used compasses for direction finding since the 11th century A.D. and for navigation since the
12th century . Although the magnetic declination does shift with time , this wandering is slow enough that a simple compass remains useful for navigation .
Using magnetoception various other organisms , ranging from some types of bacteria to pigeons , use the Earth 's magnetic field for orientation and navigation .
Main characteristics ( edit ) Description ( edit ) At any location , the Earth 's magnetic field can be represented by a three - dimensional vector . A typical
procedure for measuring its direction is to use a compass to determine the direction of magnetic North . Its angle relative to true North is the declination ( D
) or variation . Facing magnetic North , the angle the field makes with the horizontal is the inclination ( I ) or magnetic dip . The intensity ( F ) of the
field is proportional to the force it exerts on a magnet .
</item 17>

<item 18>
Earth's magnetic field
It was compiled from satellite , marine , aeromagnetic and ground magnetic surveys . The latest version , EMM2015 , includes data from The European Space Agency
's Swarm satellite mission . Biomagnetism ( edit ) Main article : Magnetoception Animals including birds and turtles can detect the Earth 's magnetic field ,
and use the field to navigate during migration . Some researchers have found that cows and wild deer tend to align their bodies north - south while relaxing ,
but not when the animals are under high - voltage power lines , suggesting that magnetism is responsible . Other researchers reported in 2011 that they could
not replicate those findings using different Google Earth images . Researchers found out that very weak electromagnetic fields disrupt the magnetic compass used
by European robins and other songbirds to navigate using the Earth 's magnetic field . Neither power lines nor cellphone signals are to blame for the
electromagnetic field effect on the birds , according to the new study published in the 8 May 2014 edition of the journal Nature . Instead , the culprits
consist of frequencies between 2 kHz and 5 MHz , such as AM radio signals and ordinary electronic equipment that might be found in businesses or private homes .
</item 18>

<item 19>
Earth's magnetic field
The nature of Earth 's magnetic field is one of heteroscedastic fluctuation . An instantaneous measurement of it , or several measurements of it across the span
of decades or centuries , are not sufficient to extrapolate an overall trend in the field strength . It has gone up and down in the past for unknown reasons .
Also , noting the local intensity of the dipole field ( or its fluctuation ) is insufficient to characterize Earth 's magnetic field as a whole , as it is not
strictly a dipole field . The dipole component of Earth 's field can diminish even while the total magnetic field remains the same or increases . The Earth 's
magnetic north pole is drifting from northern Canada towards Siberia with a presently accelerating rate -- 10 kilometres ( 6.2 mi ) per year at the beginning of
the 20th century , up to 40 kilometres ( 25 mi ) per year in 2003 , and since then has only accelerated . Physical origin ( edit ) Main article : Dynamo theory
The Earth 's magnetic field is believed to be generated by electric currents in the conductive material of its core , created by convection currents due to heat
escaping from the core .
</item 19>

<item 20>
Earth's magnetic field
Bibcode : 1995Natur. 374 ... 687C . doi : 10.1038 / 374687a0 . ( also available online at es.ucsc.edu ) Jump up ^ Coe , R.S. ; Jarboe , N.A. ; Le Goff , M. ;
Petersen , N. ( 15 August 2014 ) . `` Demise of the rapid - field - change hypothesis at Steens Mountain : The crucial role of continuous thermal
demagnetization '' . Earth and Planetary Science Letters. 400 : 302 -- 312 . Bibcode : 2014E&PSL. 400 ... 302C . doi : 10.1016 / j. epsl. 2014.05. 036 . Jump up
^ McElhinney , T.N.W. ; Senanayake , W.E. ( 1980 ) . `` Paleomagnetic Evidence for the Existence of the Geomagnetic Field 3.5 Ga Ago '' . Journal of Geophysical
Research . 85 : 3523 .
</item 20>
=== END ITEM id=c63cdfaee1d7e8c6 ===
