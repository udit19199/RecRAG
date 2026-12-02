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

=== ITEM id=c1263fbd838eb547 ===
Gold sentences and facts:
Sentence 0: The formation of ATP from ADP and P is energetically unfavorable and would normally proceed in the reverse direction . In order to drive this reaction forward , ATPase couples ATP synthesis during cellular respiration to an electrochemical gradient created by the difference in proton ( H ) concentration across the mitochondrial membrane in eukaryotes or the plasma membrane in bacteria . During photosynthesis in plants , ATP is synthesized by ATPase using a proton gradient created in the thylakoid lumen through the thylakoid membrane and into the chloroplast stroma .
  Fact 0.0: The formation of ATP from ADP and P is energetically unfavorable.
  Fact 0.1: The formation of ATP from ADP and P would normally proceed in the reverse direction.
  Fact 0.2: ATPase couples ATP synthesis during cellular respiration to an electrochemical gradient in order to drive the reaction forward.
  Fact 0.3: The electrochemical gradient is created by the difference in proton (H) concentration across the mitochondrial membrane in eukaryotes.
  Fact 0.4: The electrochemical gradient is created by the difference in proton (H) concentration across the plasma membrane in bacteria.
  Fact 0.5: During photosynthesis in plants, ATP is synthesized by ATPase using a proton gradient.
  Fact 0.6: During photosynthesis in plants, the proton gradient is created in the thylakoid lumen through the thylakoid membrane.
  Fact 0.7: During photosynthesis in plants, the proton gradient passes into the chloroplast stroma.
Sentence 1: Located within the thylakoid membrane and the inner mitochondrial membrane , ATP synthase consists of two regions F and F. F causes rotation of F and is made of c - ring and subunits a , b , d , F6. F is made of α , β , γ , δ ( \ displaystyle \ alpha , \ beta , \ gamma , \ delta ) subunits . F has a water soluble par that can hydrolyze ATP . F on the other hand has mainly hydrophobic regions . F F creates a pathway for protons movement across the membrane .
  Fact 1.0: ATP synthase is located within the thylakoid membrane and the inner mitochondrial membrane.
  Fact 1.1: ATP synthase consists of two regions, F and F.
  Fact 1.2: The F region causes rotation of the F region.
  Fact 1.3: The F region is made of a c-ring and subunits a, b, d, and F6.
  Fact 1.4: The F region is made of alpha, beta, gamma, and delta subunits.
  Fact 1.5: The F region has a water soluble part that can hydrolyze ATP.
  Fact 1.6: The F region has mainly hydrophobic regions.
  Fact 1.7: The F and F regions together create a pathway for protons to move across the membrane.
Sentence 2: The crystal structure of the F showed alternating alpha and beta subunits ( 3 of each ) , arranged like segments of an orange around a rotating asymmetrical gamma subunit . According to the current model of ATP synthesis ( known as the alternating catalytic model ) , the transmembrane potential created by ( H+ ) proton cations supplied by the electron transport chain , drives the ( H+ ) proton cations from the intermembrane space through the membrane via the F region of ATP synthase . A portion of the F ( the ring of c - subunits ) rotates as the protons pass through the membrane . The c - ring is tightly attached to the asymmetric central stalk ( consisting primarily of the gamma subunit ) , causing it to rotate within the alpha beta of F causing the 3 catalytic nucleotide binding sites to go through a series of conformational changes that leads to ATP synthesis . The major F subunits are prevented from rotating in sympathy with the central stalk rotor by a peripheral stalk that joins the alpha beta to the non-rotating portion of F. The structure of the intact ATP synthase is currently known at low - resolution from electron cryo - microscopy ( cryo - EM ) studies of the complex . The cryo - EM model of ATP synthase suggests that the peripheral stalk is a flexible structure that wraps around the complex as it joins F to F. Under the right conditions , the enzyme reaction can also be carried out in reverse , with ATP hydrolysis driving proton pumping across the membrane .
  Fact 2.0: The crystal structure of the F region showed alternating alpha and beta subunits, three of each.
  Fact 2.1: The alpha and beta subunits are arranged like segments of an orange around a rotating asymmetrical gamma subunit.
  Fact 2.2: The current model of ATP synthesis is known as the alternating catalytic model.
  Fact 2.3: In the alternating catalytic model, the transmembrane potential created by proton cations supplied by the electron transport chain drives proton cations from the intermembrane space through the membrane via the F region of ATP synthase.
  Fact 2.4: A portion of the F region, the ring of c-subunits, rotates as protons pass through the membrane.
  Fact 2.5: The c-ring is tightly attached to the asymmetric central stalk, which consists primarily of the gamma subunit.
  Fact 2.6: The c-ring causes the central stalk to rotate within the alpha and beta subunits of F.
  Fact 2.7: The rotation causes the 3 catalytic nucleotide binding sites to go through a series of conformational changes that leads to ATP synthesis.
  Fact 2.8: The major F subunits are prevented from rotating in sympathy with the central stalk rotor by a peripheral stalk.
  Fact 2.9: The peripheral stalk joins the alpha and beta subunits to the non-rotating portion of F.
  Fact 2.10: The structure of the intact ATP synthase is currently known at low resolution from electron cryo-microscopy (cryo-EM) studies of the complex.
  Fact 2.11: The cryo-EM model of ATP synthase suggests that the peripheral stalk is a flexible structure that wraps around the complex as it joins F to F.
  Fact 2.12: Under the right conditions, the enzyme reaction can also be carried out in reverse.
  Fact 2.13: In reverse, ATP hydrolysis drives proton pumping across the membrane.

Retrieved items:
<item 1>
ATP synthase
The cryo - EM model of ATP synthase suggests that the peripheral stalk is a flexible structure that wraps around the complex as it joins F to F. Under the right
conditions , the enzyme reaction can also be carried out in reverse , with ATP hydrolysis driving proton pumping across the membrane . The binding change
mechanism involves the active site of a β subunit 's cycling between three states . In the `` loose '' state , ADP and phosphate enter the active site ; in the
adjacent diagram , this is shown in pink . The enzyme then undergoes a change in shape and forces these molecules together , with the active site in the
resulting `` tight '' state ( shown in red ) binding the newly produced ATP molecule with very high affinity . Finally , the active site cycles back to the open
state ( orange ) , releasing ATP and binding more ADP and phosphate , ready for the next cycle of ATP production . Physiological role ( edit ) Like other
enzymes , the activity of F F ATP synthase is reversible .
</item 1>

<item 2>
ATP synthase
This may have evolved to carry out the reverse reaction and act as an ATP synthase . In different species ( edit ) E coli ( edit ) E. coli ATP synthase is the
simplest known form of ATP synthase , with 8 different subunit types . Yeast ( edit ) Yeast ATP synthase is one of the best - studied eukaryotic ATP synthases ;
and five F , eight F subunits , and seven associated proteins have been identified . Most of these proteins have homologues in other eukaryotes . Plant ( edit )
In plants , ATP synthase is also present in chloroplasts ( CF F - ATP synthase ) . The enzyme is integrated into thylakoid membrane ; the CF - part sticks into
stroma , where dark reactions of photosynthesis ( also called the light - independent reactions or the Calvin cycle ) and ATP synthesis take place . The overall
structure and the catalytic mechanism of the chloroplast ATP synthase are almost the same as those of the mitochondrial enzyme . However , in chloroplasts , the
proton motive force is generated not by respiratory electron transport chain but by primary photosynthetic proteins .
</item 2>

<item 3>
ATP synthase
According to the current model of ATP synthesis ( known as the alternating catalytic model ) , the transmembrane potential created by ( H+ ) proton cations
supplied by the electron transport chain , drives the ( H+ ) proton cations from the intermembrane space through the membrane via the F region of ATP synthase .
A portion of the F ( the ring of c - subunits ) rotates as the protons pass through the membrane . The c - ring is tightly attached to the asymmetric central
stalk ( consisting primarily of the gamma subunit ) , causing it to rotate within the alpha beta of F causing the 3 catalytic nucleotide binding sites to go
through a series of conformational changes that leads to ATP synthesis . The major F subunits are prevented from rotating in sympathy with the central stalk
rotor by a peripheral stalk that joins the alpha beta to the non-rotating portion of F. The structure of the intact ATP synthase is currently known at low -
resolution from electron cryo - microscopy ( cryo - EM ) studies of the complex .
</item 3>

<item 4>
ATP synthase
Chloroplast Electron transfer chain Flavoprotein Mitochondrion Oxidative phosphorylation P - ATPase Proton pump Rotating locomotion in living systems
Transmembrane ATPase V - ATPase References ( edit ) Jump up ^ Okuno D , Iino R , Noji H ( April 2011 ) . `` Rotation and structure of FOF1 - ATP synthase '' .
Journal of Biochemistry . 149 ( 6 ) : 655 -- 64 . doi : 10.1093 / jb / mvr049 . PMID 21524994 . Jump up ^ Junge W , Nelson N ( June 2015 ) . `` ATP synthase ''
. Annual Review of Biochemistry . 84 : 631 -- 57 . doi : 10.1146 / annurev - biochem - 060614 - 034124 . PMID 25839341 . Jump up ^ Kagawa Y , Racker E ( May
1966 ) . `` Partial resolution of the enzymes catalyzing oxidative phosphorylation. 8 .
</item 4>

<item 5>
ATP synthase
Large - enough quantities of ATP cause it to create a transmembrane proton gradient , this is used by fermenting bacteria that do not have an electron transport
chain , but rather hydrolyze ATP to make a proton gradient , which they use to drive flagella and the transport of nutrients into the cell . In respiring
bacteria under physiological conditions , ATP synthase , in general , runs in the opposite direction , creating ATP while using the proton motive force created
by the electron transport chain as a source of energy . The overall process of creating energy in this fashion is termed oxidative phosphorylation . The same
process takes place in the mitochondria , where ATP synthase is located in the inner mitochondrial membrane and the F - part projects into mitochondrial matrix
. The consumption of ATP by ATP - synthase pumps proton cations into the matrix . Evolution ( edit ) The evolution of ATP synthase is thought to have been
modular whereby two functionally independent subunits became associated and gained new functionality . This association appears to have occurred early in
evolutionary history , because essentially the same structure and activity of ATP synthase enzymes are present in all kingdoms of life .
</item 5>

<item 6>
ATP synthase
ATP synthase - wikipedia ATP synthase Jump to : navigation , search ATP Synthase Molecular model of ATP synthase determined by X-ray crystallography . Stator is
not shown here . Identifiers EC number 3.6. 3.14 CAS number 9000 - 83 - 3 Databases IntEnz IntEnz view BRENDA BRENDA entry ExPASy NiceZyme view KEGG KEGG entry
MetaCyc metabolic pathway PRIAM profile PDB structures RCSB PDB PDBe PDBsum Gene Ontology AmiGO / QuickGO ( show ) Search PMC articles PubMed articles NCBI
proteins ATP synthase is an enzyme that creates the energy storage molecule adenosine triphosphate ( ATP ) . ATP is the most commonly used `` energy currency ''
of cells for most organisms . It is formed from adenosine diphosphate ( ADP ) and inorganic phosphate ( P ) .
</item 6>

<item 7>
Cellular respiration
The electrons are finally transferred to exogenous oxygen and , with the addition of two protons , water is formed . Efficiency of ATP production The table
below describes the reactions involved when one glucose molecule is fully oxidized into carbon dioxide . It is assumed that all the reduced coenzymes are
oxidized by the electron transport chain and used for oxidative phosphorylation . Step coenzyme yield ATP yield Source of ATP Glycolysis preparatory phase − 2
Phosphorylation of glucose and fructose 6 - phosphate uses two ATP from the cytoplasm .
</item 7>

<item 8>
ATP synthase
A. 2 ) H ( F - type ) H transporting , mitochondrial : ATP5A1 ATP5B ATP5C1 ATP5C2 ATP5D ATP5E ATP5F1 ATP5G1 ATP5G2 ATP5G3 ATP5H ATP5I ATP5J ATP5J2 ATP5L ATP5L2
ATP5O ATP5S H ( V - type ) H transporting , lysosomal : ATP6AP1 ATP6AP2 ATP6V1A ATP6V1B1 ATP6V1B2 ATP6V1C1 ATP6V1C2 ATP6V1D ATP6V1E1 ATP6V1E2 ATP6V1F ATP6V1G1
ATP6V1G2 ATP6V1G3 ATP6V1H ATP6V0A1 ATP6V0A2 ATP6V0A4 ATP6V0B ATP6V0C ATP6V0D1 ATP6V0D2 ATP6V0E ATP6V0E1 TCIRG1 A-ATPase found in Archea P - type ATPase ( 3. A.
</item 8>

<item 9>
ATP synthase
Depiction of ATP synthase using the chemiosmotic proton gradient to power ATP synthesis through oxidative phosphorylation . In the 1960s through the 1970s ,
Paul Boyer , a UCLA Professor , developed the binding change , or flip - flop , mechanism theory , which postulated that ATP synthesis is dependent on a
conformational change in ATP synthase generated by rotation of the gamma subunit . The research group of John E. Walker , then at the MRC Laboratory of
Molecular Biology in Cambridge , crystallized the F catalytic - domain of ATP synthase . The structure , at the time the largest asymmetric protein structure
known , indicated that Boyer 's rotary - catalysis model was , in essence , correct . For elucidating this , Boyer and Walker shared half of the 1997 Nobel
Prize in Chemistry . The crystal structure of the F showed alternating alpha and beta subunits ( 3 of each ) , arranged like segments of an orange around a
rotating asymmetrical gamma subunit .
</item 9>

<item 10>
ATP synthase
The overall reaction catalyzed by ATP synthase is : ADP + P + H ⇌ ATP + H O + H The formation of ATP from ADP and P is energetically unfavorable and would
normally proceed in the reverse direction . In order to drive this reaction forward , ATPase couples ATP synthesis during cellular respiration to an
electrochemical gradient created by the difference in proton ( H ) concentration across the mitochondrial membrane in eukaryotes or the plasma membrane in
bacteria . During photosynthesis in plants , ATP is synthesized by ATPase using a proton gradient created in the thylakoid lumen through the thylakoid membrane
and into the chloroplast stroma . ATP synthase consists of two main subunits , F and F , which has a rotational motor mechanism allowing for ATP production .
Because of its rotating subunit ATP Synthase is a molecular machine .
</item 10>
=== END ITEM id=c1263fbd838eb547 ===

=== ITEM id=06eb9ecfb1166fb4 ===
Gold sentences and facts:
Sentence 0: On 19 February 2007 Disney lost a court case in Los Angeles which ruled their `` misguided claims '' to dispute the licensing agreements with Slesinger , Inc. were unjustified , but a federal ruling of 28 September 2009 , again from Judge Florence - Marie Cooper , determined that the Slesinger family had granted all trademark and copyright rights to Disney , although Disney must pay royalties for all future use of the characters . Both parties have expressed satisfaction with the outcome .
  Fact 0.0: On 19 February 2007, Disney lost a court case in Los Angeles.
  Fact 0.1: That court ruled that Disney's misguided claims to dispute the licensing agreements with Slesinger, Inc. were unjustified.
  Fact 0.2: A federal ruling of 28 September 2009 was again from Judge Florence-Marie Cooper.
  Fact 0.3: The federal ruling of 28 September 2009 determined that the Slesinger family had granted all trademark and copyright rights to Disney.
  Fact 0.4: Disney must pay royalties for all future use of the characters.
  Fact 0.5: Both parties have expressed satisfaction with the outcome.

Retrieved items:
<item 1>
Disney’s Winnie-the-Pooh adaptations include theatrical shorts from 1966–1983, such as *The Honey Tree*, *The Blustery Day*, and *Tigger Too*. *The Many
Adventures of Winnie the Pooh* (1977) combined three shorts. Other theatrical features include *The Tigger Movie* (2000), *Piglet’s Big Movie* (2003), *Pooh’s
Heffalump Movie* (2005), and
</item 1>

<item 2>
Winnie-the-Pooh
OCLC WorldCat . Retrieved 15 January 2016 . Jump up ^ `` Tigger comes to the forest : and other stories '' . OCLC WorldCat . Retrieved 15 January 2016 . Jump up
^ `` His Master 's Voice Speaks Again '' . Playthings . November 1932 . Jump up ^ Fleming Jr. , Mike . `` Disney Sets Live - Action ' Winnie The Pooh ' Film ;
Alex Ross Perry To Write '' . Deadline . Retrieved 6 April 2015 . Jump up ^ Lincoln , Ross A. ( 18 November 2016 ) . `` Marc Forster To Helm Live - Action '
Christopher Robin ' Based On ' Winnie The Pooh ' Character '' . Deadline . Jump up ^ `` Russian animation in letters and figures `` Winnie the Pooh '' `` .
Animator.ru . Retrieved 9 March 2015 . Jump up ^ Biography : Willie Rushton . BBC . Retrieved 11 March 2015 . Jump up ^ `` Mini Adventures of Winnie the Pooh ''
. IMDb.
</item 2>

<item 3>
Winnie-the-Pooh
Parker Brothers introduced A.A. Milne 's Winnie - the - Pooh Game in 1933 , again with Pooh in his red shirt . In the 1940s , Agnes Brush created the first
plush dolls with Pooh in his red shirt . Shepard had drawn Pooh with a shirt as early as the first Winnie - The - Pooh book , which was subsequently coloured
red in later coloured editions . Disney ownership era ( 1966 -- present ) Main article : Winnie the Pooh ( franchise ) After Slesinger 's death in 1953 , his
wife , Shirley Slesinger Lasswell , continued developing the character herself . In 1961 , she licensed rights to Walt Disney Productions in exchange for
royalties in the first of two agreements between Stephen Slesinger , Inc. and Disney . The same year , A.A. Milne 's widow , Daphne Milne , also licensed
certain rights , including motion picture rights , to Disney . Since 1966 , Disney has released numerous animated productions starring Winnie the Pooh and
related characters .
</item 3>

<item 4>
“Winnie-the-Pooh Meets the Queen,” published in 2016, commemorated both Pooh’s 90th anniversary and Queen Elizabeth II’s 90th birthday. In 1930, Stephen
Slesinger acquired US and Canadian rights to Pooh for a $1,000 advance and 66% of his income. By 1931, Pooh was a $50-million-a-year business. Over three
decades, Slesinger created many Pooh products and media
</item 4>

<item 5>
The references cover Winnie-the-Pooh’s origins and Ashdown Forest setting, A.A. Milne’s biography and 1925 story, E.H. Shepard’s archive, Pooh Bridge
preservation, a 90th-anniversary recording, and the song “House at Pooh Corner.” They also cite a 2017 BBC report on China’s censorship of Pooh and link to
related media and reference resources.
</item 5>

<item 6>
Winnie-the-Pooh
A further special story , Winnie - the - Pooh Meets the Queen , was published in 2016 to mark the 90th anniversary of Milne 's creation and the 90th birthday of
Elizabeth II . It sees Winnie the Pooh meet the Queen at Buckingham Palace . Stephen Slesinger On 6 January 1930 , Stephen Slesinger purchased US and Canadian
merchandising , television , recording and other trade rights to the `` Winnie - the - Pooh '' works from Milne for a $1000 advance and 66 % of Slesinger 's
income , creating the modern licensing industry . By November 1931 , Pooh was a $50 million - a-year business . Slesinger marketed Pooh and his friends for more
than 30 years , creating the first Pooh doll , record , board game , puzzle , US radio broadcast ( NBC ) , animation , and motion picture film . Red shirt Pooh
The first time Pooh and his friends appeared in colour was 1932 , when he was drawn by Slesinger in his now - familiar red shirt and featured on an RCA Victor
picture record .
</item 6>

<item 7>
Winnie-the-Pooh
These have included theatrical featurettes , television series , and direct - to - video films , as well as the theatrical feature - length films The Tigger
Movie , Piglet 's Big Movie , Pooh 's Heffalump Movie , and Winnie the Pooh . Merchandising revenue dispute Pooh videos , soft toys , and other merchandise
generate substantial annual revenues for Disney . The size of Pooh stuffed toys ranges from Beanie and miniature to human - sized . In addition to the stylised
Disney Pooh , Disney markets Classic Pooh merchandise which more closely resembles E.H. Shepard 's illustrations . In 1991 , Stephen Slesinger , Inc. filed a
lawsuit against Disney which alleged that Disney had breached their 1983 agreement by again failing to accurately report revenue from Winnie the Pooh sales .
Under this agreement , Disney was to retain approximately 98 % of gross worldwide revenues while the remaining 2 % was to be paid to Slesinger . In addition ,
the suit alleged that Disney had failed to pay required royalties on all commercial exploitation of the product name .
</item 7>

<item 8>
Winnie-the-Pooh
Benjamin Hoff used Milne 's characters in The Tao of Pooh and The Te of Piglet to explain Taoism . Similarly , Frederick Crews wrote essays about the Pooh books
in abstruse academic jargon in The Pooh Perplex and Postmodern Pooh to satirise a range of philosophical approaches . Pooh and the Philosophers by John T.
Williams uses Winnie the Pooh as a backdrop to illustrate the works of philosophers including Descartes , Kant , Plato and Nietzsche . One of the best known
characters in British children 's literature , a 2011 poll saw Winnie the Pooh voted onto the list of icons of England . Forbes magazine ranked Pooh the most
valuable fictional character in 2002 , with merchandising products alone generating more than $5.9 billion that year . In 2005 , Pooh generated $6 billion , a
figure surpassed by only Mickey Mouse . In 2006 , Pooh received a star on the Hollywood Walk of Fame , marking the 80th birthday of Milne 's creation .
</item 8>

<item 9>
Winnie-the-Pooh
The bear cub was purchased from a hunter for $20 by Canadian Lieutenant Harry Colebourn in White River , Ontario , Canada , while en route to England during the
First World War . He named the bear `` Winnie '' after his adopted hometown in Winnipeg , Manitoba . `` Winnie '' was surreptitiously brought to England with
her owner , and gained unofficial recognition as The Fort Garry Horse regimental mascot . Colebourn left Winnie at the London Zoo while he and his unit were in
France ; after the war she was officially donated to the zoo , as she had become a much loved attraction there . Pooh the swan appears as a character in its own
right in When We Were Very Young . In the first chapter of Winnie - the - Pooh , Milne offers this explanation of why Winnie - the - Pooh is often called simply
`` Pooh '' : But his arms were so stiff ... they stayed up straight in the air for more than a week , and whenever a fly came and settled on his nose he had to
blow it off . And I think -- but I am not sure -- that that is why he is always called Pooh .
</item 9>

<item 10>
Winnie-the-Pooh
Winnie - the - Pooh - wikipedia Winnie - the - Pooh Jump to : navigation , search `` Pooh '' redirects here . For other uses , see Pooh ( disambiguation ) . ``
Hunny '' redirects here . For the food , see Honey . This article is about the fictional character . For the songwriter , see Poo Bear . For other uses , see
Winnie - the - Pooh ( disambiguation ) . Winnie - the - Pooh Pooh in an illustration by E.H. Shepard First appearance When We Were Very Young ( 1924 ) ( As
Edward Bear ) Winnie - the - Pooh ( As Winnie - the - Pooh ) Created by A.A. Milne Information Gender Male Winnie - the - Pooh , also called Pooh Bear , is a
fictional anthropomorphic teddy bear created by English author A.A. Milne . The first collection of stories about the character was the book Winnie - the - Pooh
( 1926 ) , and this was followed by The House at Pooh Corner ( 1928 ) .
</item 10>

<item 11>
The text is a collection of references about Winnie-the-Pooh, covering a 2009 sequel and a 2016 story featuring a penguin and the Queen; Pooh’s commercial and
literary history; books, recordings, animation, and Disney live-action films; Russian adaptations and Willie Rushton; philosophical and cultural commentary; and
Pooh’s status as an English icon, top-earning fictional character, and Hollywood Walk of Fame honoree. It also cites Oxford University Press, World
</item 11>

<item 12>
Disney has produced numerous Pooh adaptations, including TV and direct-to-video works and four theatrical films. Pooh merchandise generates substantial revenue,
prompting a long dispute: Slesinger, Inc. alleged underreported sales and unpaid royalties. After years of litigation and appeals, courts upheld Disney’s
rights, while requiring royalties for future use; both sides accepted the 2009 ruling. Stage adaptations included plays and musicals from 1931 onward, including
a 1977 Christmas production.
</item 12>

<item 13>
Winnie-the-Pooh
17 February 2007 . Retrieved 15 May 2008 . Jump up ^ James , Meg ( 29 September 2009 ) . `` Pooh rights belong to Disney , judge rules '' . Los Angeles Times .
Retrieved 5 October 2009 . Jump up ^ Shea , Joe ( 4 October 2009 ) . `` The gordian knot of Pooh rights is finally untied in federal court '' . The American
Reporter . Retrieved 5 October 2009 . Jump up ^ `` Hastings Marionettes : Will Open Holiday Season at Guild Theatre on Saturday '' . The New York Times . 22
December 1931 . p. 28 . Jump up ^ `` Ian Carmichael And Full Cast -- The House at Pooh Corner -- HMV Junior Record Club -- UK -- 7EG 117 '' . 45cat. 23 July
2010 . Retrieved 5 November 2011 . Jump up ^ `` Winnie the Pooh '' . OCLC WorldCat . Retrieved 15 January 2016 .
</item 13>

<item 14>
Winnie-the-Pooh is a fictional bear introduced in 1924 and a character in 20th-century British children’s literature, later central to a Disney franchise set in
the Hundred Acre Wood. The material lists related books, songs, attractions, characters, toys, teddy-bear makers and museums, plus events such as teddy-bear
parachuting and tosses. It also includes related fictional bears and catalogue identifiers, including VIAF, LCCN, GND and N
</item 14>

<item 15>
Winnie-the-Pooh
Winnie the Pooh , included in Pooh 's Heffalump Halloween Movie 1998 : A Winnie the Pooh Thanksgiving , included in Seasons of Giving 1999 : A Valentine for You
Direct - to - video shorts 1990 : Winnie the Pooh 's ABC of Me Direct - to - video features 1997 : Pooh 's Grand Adventure : The Search for Christopher Robin
1999 : Seasons of Giving * 2001 : The Book of Pooh : Stories from the Heart 2002 : A Very Merry Pooh Year * 2004 : Springtime with Roo 2005 : Pooh 's Heffalump
Halloween Movie 2007 : Super Sleuth Christmas Movie 2009 : Tigger & Pooh and a Musical Too 2010 : Super Duper Super Sleuths These features integrate stories
from The New Adventures of Winnie the Pooh and / or holiday specials with new footage . Legacy A plaque on Winnie - the - Pooh Street ( ulica Kubusia Puchatka )
in Warsaw Winnie the Pooh has inspired multiple texts to explain complex philosophical ideas .
</item 15>

<item 16>
The citations document disputes over Winnie-the-Pooh royalties and copyright, including lawsuits involving Disney and the Slesinger family. Reports from
2007–2009 describe court rulings, appeals, and a 2009 federal decision affirming Disney’s rights. Other references cover a 1931 marionette performance, a UK
audio recording, and a WorldCat catalog entry.
</item 16>

<item 17>
Winnie-the-Pooh, created by A.A. Milne and illustrated by E.H. Shepard, evolved from Christopher Robin’s teddy bear, first called Edward in 1924; the character
debuted as Pooh in 1925. Inspired by Ashdown Forest, the stories became classic books, poems, recordings, stage works, and Disney films and television series.
Pooh’s popularity fueled extensive merchandising and a long royalties dispute, resolved largely in Disney’s favor in 200
</item 17>

<item 18>
Winnie-the-Pooh
were unjustified , but a federal ruling of 28 September 2009 , again from Judge Florence - Marie Cooper , determined that the Slesinger family had granted all
trademark and copyright rights to Disney , although Disney must pay royalties for all future use of the characters . Both parties have expressed satisfaction
with the outcome . Adaptations Theatre Winnie - the - Pooh at the Guild Theater Sue Hastings Marionettes , 1931 Winnie - the - Pooh , a play in three acts
Dramatized by Kristin Sergel , Dramatic Publishing Company , 1957 Winnie - the - Pooh , a musical comedy in two acts Lyrics by A.A. Milne and Kristin Sergel ,
Music by Allan Jay Friedman , Book by Kristin Sergel , Dramatic Publishing Company , 1964 A Winnie - the - Pooh Christmas Tail , In Which Winnie - the - Pooh
and His Friends Help Eeyore Have a Very Merry Christmas ( Or a Very Happy Birthday . ) Book , Music and Lyrics by James W. Rogers , Dramatic Publishing Company
, 1977 `` Bother !
</item 18>

<item 19>
Winnie-the-Pooh
Jump up ^ `` The Curse of Pooh . '' Fortune . Jump up ^ `` The Pooh Files '' The Albion Monitor . Jump up ^ Nelson , Valerie J ( 20 July 2007 ) . `` Shirley
Slesinger Lasswell , 84 ; fought Disney over Pooh royalties '' . Los Angeles Times . Retrieved 14 August 2007 . Jump up ^ `` Judge dismisses Winnie the Pooh
lawsuit '' The Disney Corner . Jump up ^ James , Meg ( 26 September 2007 ) . `` Disney wins lawsuit ruling on Pooh rights '' . Los Angeles Times . Retrieved 26
September 2007 . Jump up ^ `` Winnie the Pooh goes to court '' USA Today Jump up ^ `` USATODAY.com -- Justices wo n't hear copyright appeal by relative of
Winnie the Pooh '' . USA Today . Associated Press . Jump up ^ `` Disney loses court battle in Winnie the Pooh copyright case '' . ABC News . 17 February 2007 .
Retrieved 15 May 2008 .
</item 19>

<item 20>
Winnie-the-Pooh
Clockwise from bottom left : Tigger , Kanga , Edward Bear ( `` Winnie - the - Pooh '' ) , Eeyore , and Piglet . Roo was lost long ago ; the other characters
were made up for the stories . A.A. Milne named the character Winnie - the - Pooh after a teddy bear owned by his son , Christopher Robin Milne , who was the
basis for the character Christopher Robin . The rest of Christopher Robin Milne 's toys -- Piglet , Eeyore , Kanga , Roo and Tigger -- were incorporated into
Milne 's stories . Two more characters , Owl and Rabbit , were created by Milne 's imagination , while Gopher was added to the Disney version . Christopher
Robin 's toy bear is on display at the Main Branch of the New York Public Library in New York City . Harry Colebourn and Winnie , 1914 Christopher Milne had
named his toy bear after Winnie , a Canadian black bear he often saw at London Zoo , and `` Pooh '' , a swan they had met while on holiday .
</item 20>
=== END ITEM id=06eb9ecfb1166fb4 ===

=== ITEM id=511c030b8a4db246 ===
Gold sentences and facts:
Sentence 0: Pulandian District () is one of the seven districts under the administration of Dalian, located in the south of Liaoning province, People's Republic of China.
  Fact 0.0: Pulandian District is one of the seven districts under the administration of Dalian.
  Fact 0.1: Pulandian District is located in the south of Liaoning province.
  Fact 0.2: Liaoning province is in the People's Republic of China.
Sentence 1: Kaiyuan () is a county-level city in the northeast of Liaoning, People's Republic of China, bordering Jilin for a small section to the north.
  Fact 1.0: Kaiyuan is a county-level city.
  Fact 1.1: Kaiyuan is in the northeast of Liaoning.
  Fact 1.2: Liaoning is in the People's Republic of China.
  Fact 1.3: Kaiyuan borders Jilin for a small section to the north.

Retrieved items:
<item 1>
Fuzhoucheng
Fuzhou, also Fuzhoucheng () is a town under the administration of Wafangdian City, in southern Liaoning province, China.

 It lies at the intersection of China National Highway 202 and Liaoning Provincial Highway 313, 57 km north by road from Pulandian.

 Dahe Reservoir is located several kilometres to the east.

 There is a 74,132 acres (30,000 hectares) bird reserve nearby with species such as Swan goose and Hooded crane about 15 km southwest of the town.

 , it has 2 residential communities (社区) and 14 villages under its administration.
</item 1>

<item 2>
Dujiangyan City
Dujiangyan () is a county-level city, a subdivision of Chengdu, the capital of Sichuan Province, People's Republic of China.

 Its north-west region forms a border with sourthern Ngawa Tibetan and Qiang Autonomous Prefecture.

 It has an area of 1208 km2 and had a population of 600,000 in 2003.
</item 2>

<item 3>
Kaiyuan, Liaoning
Kaiyuan () is a county-level city in the northeast of Liaoning, People's Republic of China, bordering Jilin for a small section to the north.

 It is under the administration of Tieling City, the centre of which lies 33 km to the southwest.
</item 3>

<item 4>
Xingcheng
Xingcheng (), former name Ningyuan (宁远), is a county-level city of southwest Liaoning province, China, with a population of approximately 140,000 urban
inhabitants, and is located on the Liaodong Bay, i.e. the northern coast of the Bohai Sea.

 Currently under the administration of Huludao City, the area is steeped in history, and contains one of the best preserved Ming Dynasty towns in China, as well
as functioning as a laidback summer resort.
</item 4>

<item 5>
Qinghe District, Tieling
Qinghe District () is a district of Tieling, Liaoning province, People's Republic of China.

 However, it is located closer to Kaiyuan City than it is to downtown Tieling, which lies 39 km to the southwest.
</item 5>

<item 6>
Lingwai Daida
Lingwai Daida (), variously translated as "Representative Answers from the Region beyond the Mountains", "Notes Answering [Curious Questions] from the land
beyond the Pass" or other similar titles, is a 12th century geographical treatise written by Zhou Qufei ().

 It contains information on the geography, history, social custom and economy of territories of southern China, Guangxi in particular.

 It also includes descriptions of oversea states as far away as Africa and southern Spain.
</item 6>

<item 7>
Pungdo
Pung Island (Korean: 풍도 , Pungdo) is a small populated island on the Yellow Sea, located in within the municipal borders of Ansan city, Gyeonggi Province, South
Korea, about 74 km South West of Seoul, the country's capital town, and 24 km south of the larger Daebudo island.
</item 7>

<item 8>
Dafeng District
Dafeng () is a coastal district under the administration of Yancheng, Jiangsu province, China.

 Located on the Jiangsu North Plain with a coastline of 112 km , Dafeng was historically one of the largest salt-making areas in China and now is famed for its
well preserved eco-system and numerous national conservation parks.

 The district has the largest national nature reserve for a rare deer species, Père David's Deer or Milu (麋鹿 ) in Chinese.

 It borders the prefecture-level city of Taizhou to the southwest.
</item 8>

<item 9>
Taiyang Subdistrict
Taiyang Subdistrict () is a subdistrict of Wafangdian, Dalian District, Liaoning, China.

 It is based around the small town of Taiyang, Taiyangsheng or Taiyangshengxiang, which lies 19 kilometres east by road of Fuzhou, 64 kilometres north by road
from Pulandian.

 To the east is the DFM reservoir.
</item 9>

<item 10>
Qionghai
Qionghai () is one of the seven county-level cities of Hainan province, China.

 Although called a "city", Qionghai refers to a large land area in Hainan - an area which was once a county.

 Within this area is the main city, Qionghai City.

 It is located in the east of the island at the mouth of the Wanquan River, 86 km from the provincial capital of Haikou.

 It has an area of 1692 km2 and in 2010, it had a population of 483,217.
</item 10>

<item 11>
Hulunbuir
Hulunbuir or Hulun Buir (Mongolian: ; , "Hūlúnbèi'ěr") is a region that is governed as a prefecture-level city in northeastern Inner Mongolia, in China.

 Its administrative center is located at Hailar District, its largest urban area.

 Major scenic features are the high steppes of the Hulun Buir grasslands, the Hulun and Buir lakes (the latter partially in Mongolia), and the Khingan range.

 Hulun Buir borders Russia to the north and west, Mongolia to the south and west, Heilongjiang province to the east and Hinggan League to the direct south.

 Hulunbuir is a linguistically diverse area: next to Mandarin Chinese, Mongolian dialects such as Khorchin and Buryat, the Mongolic language Dagur and some
Tungusic languages are spoken there.
</item 11>

<item 12>
Pulandian District
Pulandian District () is one of the seven districts under the administration of Dalian, located in the south of Liaoning province, People's Republic of China.

 Its area is 2769.90 km² and its permanent population as of 2010 is 741,230.

 The district borders the prefecture-level city of Yingkou to the north.
</item 12>

<item 13>
Hailar District
Hailar District (Mongolian: ᠬᠠᠶᠢᠯᠠᠷ ᠲᠣᠭᠣᠷᠢᠭ "Qayilar toɣoriɣ" Хайлаар тойрог, Cyrillic: Хайлаар дүүрэг, "Khailaar düüreg"; ) is an urban district that serves as
the seat of the prefecture-level city Hulunbuir in northeastern Inner Mongolia, China.

 Hulunbuir, due to its massive size, is a city in administrative terms only, being mainly grassland and rural.

 Hailar, therefore, is a "de facto" city.

 Hailar can also refer to the urban area around the Hailar district, with Hulunbuir being the wider geographical region that contains the urban area.
</item 13>

<item 14>
Wenling
Wenling (Wenling dialect: Uen-lin Zy ] ; ) is a coastal county-level city in the municipal region of Taizhou, in southeastern Zhejiang province, China.

 It borders Luqiao and Huangyan to the north, Yuhuan to the south, Yueqing to the west, looks out to the East China Sea to the east.

 Wenling locates on 28°22'N, 121°21'E, approximately 300 km south of Shanghai.
</item 14>

<item 15>
Kaiyuan West Railway Station
Kaiyuan West Railway Station is a railway station of Hada Passenger Railway and located in Liaoning, China
</item 15>

<item 16>
Longkou
Longkou (), formerly Huang County (), is a port city in northeastern Shandong province, China, facing the Bohai Sea to the north and the Laizhou Bay to the
west.

 Longkou, a county-level city, is administered by the prefecture-level city of Yantai.

 The total population of Longkou is 620,000.
</item 16>

<item 17>
Dongtai
Dongtai () is a coastal county-level city under the administration of Yancheng, Jiangsu province, China.

 It has a population of roughly 1,170,000 estimated for 2007.

 Out of the total population, about 260,000 live in the Dongtai urban core, others are distributed in the 23 suburban towns and rural regions (Some famous towns
include Touzao, Anfeng, Qingdong, Sancang, Qianggang, Fu'an, Tangyang, etc.).

 With some Yellow Sea coast, it borders the prefecture-level cities of Nantong to the south and Taizhou to the west, and is the southernmost county-level
division of Yancheng.
</item 17>

<item 18>
Linzhou, Henan
Linzhou (), formerly Lin County (林县), is a county-level city in Anyang, Henan, China.

 Adjacent to Shanxi Province and Hebei Province, it is located in the north of Henan Province and at the eastern foot of the Taihang Mountains.

 It covers an area of 2046 square kilometers and has a population of about one million.
</item 18>

<item 19>
Shuangta, Pulandian
Shuangta () is a town under the administration of Pulandian City in southern Liaoning province, China, located 58 km northeast of downtown Pulandian and about
120 km northeast of Dalian.

 , it has 9 villages under its administration.
</item 19>

<item 20>
Wei Junxing
Wei Junxing (; born October 1955) is a Chinese politician who spent most of his career in Liaoning province in northeast China.

 In January 2015, Wei was put under investigation by the Communist Party of China's anti-corruption agency.

 Previously he served as Deputy Secretary-general of Liaoning provincial government and the Party Secretary of Kaiyuan, and briefly as Mayor of Jinzhou.
</item 20>
=== END ITEM id=511c030b8a4db246 ===

=== ITEM id=2a1c511f038a5e7d ===
Gold sentences and facts:
Sentence 0: Sanitary napkins ( also called sanitary towels or pads ) -- Rectangular pieces of material worn attached to the underwear to absorb menstrual flow , often with an adhesive backing to hold the pad in place . Disposable pads may contain wood pulp or gel products , usually with a plastic lining and bleached . Tampons -- Disposable cylinders of treated rayon / cotton blends or all - cotton fleece , usually bleached , that are inserted into the vagina to absorb menstrual flow . Disposable menstrual cups made of soft plastic -- A firm , flexible cup - shaped device worn inside the vagina to collect menstrual flow .
  Fact 0.0: Sanitary napkins are also called sanitary towels or pads.
  Fact 0.1: Sanitary napkins are rectangular pieces of material worn attached to the underwear to absorb menstrual flow.
  Fact 0.2: Sanitary napkins are often given an adhesive backing to hold the pad in place.
  Fact 0.3: Disposable sanitary pads may contain wood pulp or gel products.
  Fact 0.4: Disposable sanitary pads usually have a plastic lining and are bleached.
  Fact 0.5: Tampons are disposable cylinders of treated rayon / cotton blends or all-cotton fleece.
  Fact 0.6: Tampons are usually bleached.
  Fact 0.7: Tampons are inserted into the vagina to absorb menstrual flow.
  Fact 0.8: Disposable menstrual cups are made of soft plastic.
  Fact 0.9: Disposable menstrual cups are a firm, flexible, cup-shaped device.
  Fact 0.10: Disposable menstrual cups are worn inside the vagina.
  Fact 0.11: Disposable menstrual cups collect menstrual flow.
Sentence 1: Disposable menstrual cups made of soft plastic -- A firm , flexible cup - shaped device worn inside the vagina to collect menstrual flow .
  Fact 1.0: Disposable menstrual cups are made of soft plastic.
  Fact 1.1: Disposable menstrual cups are a firm, flexible, cup-shaped device.
  Fact 1.2: Disposable menstrual cups are worn inside the vagina.
  Fact 1.3: Disposable menstrual cups collect menstrual flow.
Sentence 2: Menstrual cups -- A firm , flexible bell - shaped device worn inside the vagina to collect menstrual flow . Menstrual cups are usually made of silicone and can last 5 years or longer .
  Fact 2.0: Menstrual cups are a firm, flexible, bell-shaped device.
  Fact 2.1: Menstrual cups are worn inside the vagina.
  Fact 2.2: Menstrual cups collect menstrual flow.
  Fact 2.3: Menstrual cups are usually made of silicone.
  Fact 2.4: Menstrual cups can last 5 years or longer.

Retrieved items:
<item 1>
Menstruation
Menstruation - wikipedia Menstruation Jump to : navigation , search This article is about humans . For other mammals , see Menstruation ( mammal ) . Figure
showing the progression of the menstrual cycle and the different hormones contributing to it . Menstruation , also known as a period or monthly , is the regular
discharge of blood and mucosal tissue ( known as menses ) from the inner lining of the uterus through the vagina . The first period usually begins between
twelve and fifteen years of age , a point in time known as menarche . However , periods may occasionally start as young as eight years old and still be
considered normal . The average age of the first period is generally later in the developing world , and earlier in the developed world . The typical length of
time between the first day of one period and the first day of the next is 21 to 45 days in young women , and 21 to 31 days in adults ( an average of 28 days ) .
Bleeding usually lasts around 2 to 7 days . Menstruation stops occurring after menopause , which usually occurs between 45 and 55 years of age .
</item 1>

<item 2>
Menstruation is uterine lining and blood shedding, usually beginning at ages 12–15; cycles and flow vary, ending at menopause. The material covers puberty,
ovulation, pregnancy and breastfeeding-related amenorrhea; PMS, cramps, abnormal bleeding, evaluation and treatments including NSAIDs and hormonal
contraception. It also discusses menstrual products, period poverty, hygiene, education, stigma, cultural and religious practices, and disputed menstrual
synchrony. Extensive references address reproductive health, menstrual
</item 2>

<item 3>
The excerpt lists two books on menstruation’s cultural history, links to Wikiquote, Wikimedia Commons, and the Museum of Menstruation, and related topics
spanning reproductive physiology, the menstrual cycle, sexual behavior, pregnancy, and menstrual disorders. It also references cultural and religious practices,
including chhaupadi and niddah, and includes Wikipedia page metadata, categories, and a list of available languages.
</item 3>

<item 4>
Around day 14 of the menstrual cycle, an ovary releases an egg. The uterine lining thickens to nourish an embryo after implantation; if pregnancy does not
occur, the lining is shed as menstruation. The text outlines topics including cycle frequency, cramps, mood changes, bleeding and disorders, ovulation
suppression, menstrual management products, and cultural and religious traditions or taboos.
</item 4>

<item 5>
Menstrual products include disposable pads, tampons, and cups, plus reusable cups, cloth pads, absorbent underwear, sponges, and towels; cups can last five
years or more. People unable to afford commercial products may use improvised materials such as cloth, leaves, paper, or ash. Menstruation-related traditions
vary: Islam restricts prayer, fasting, and some practices; Jewish, Hindu, and Christian cultures have differing rules or taboos. Some societies isolate
menstruating women
</item 5>

<item 6>
The excerpt is a collection of sources on menstruation-related topics, including dysmenorrhea prevalence and risk factors, clinical guidance, menstrual
suppression with extended-use combined oral contraceptives, and evidence on NSAIDs for menstrual pain. It also cites articles on heavy bleeding, cramps and PMS,
ectopic pregnancy presentation, and menstrual problems among adolescent girls.
</item 6>

<item 7>
Menstruation
Menstrual cups are usually made of silicone and can last 5 years or longer . Reusable cloth pads -- Pads that are made of cotton ( often organic ) , terrycloth
, or flannel , and may be handsewn ( from material or reused old clothes and towels ) or storebought . Padded panties or period - proof underwear -- Reusable
cloth ( usually cotton ) underwear with extra absorbent layers sewn in to absorb flow . Some also use patented technology to be leak resistant , such as the
brand THINX . Sea sponges -- Natural sponges , worn internally like a tampon to absorb menstrual flow . Blanket , towel -- ( also known as a draw sheet ) --
large reusable piece of cloth , most often used at night , placed between legs to absorb menstrual flow . Non-commercial items In developing countries , many
poor women can not afford commercial feminine hygiene products . Instead , they use materials found in the environment or other improvised materials .
</item 7>

<item 8>
Menstruation
This is in part due to the segregation of male and female peers during educational sessions . Failure to teach an accurate understanding of menstruation to
students of all genders has social implications for gendered relationships and the objectification of women 's bodies . Discomfort arises when students do not
have access to the same information , reinforcing the belief `` that menstruation is gross and should be kept hidden '' . Girls are encouraged to conceal the
fact that they may be menstruating in order to be considered desirable . Sexual harassment and teasing about menstruation cause girls anxiety as they must
struggle to ensure that they give no sign of menstruation . Effective educational programs are essential to providing children and adolescents with clear and
accurate information about menstruation . Several education and sexual health experts have studied the key features necessary for such programs . Some experts
maintain that schools are an appropriate place for menstrual education to take place because they are an institution that young people attend consistently .
Schools are intended to expand students ' knowledge and thus serve as an appropriate site for conveying menstrual education . Other experts argue that programs
led by peers or third - party agencies are more effective than those taught in the school classroom .
</item 8>

<item 9>
Period poverty affects at least 500,000 women worldwide; high product costs can force improvisation and cause missed or abandoned schooling. In Scotland, one in
five women reportedly improvised with items such as toilet paper or old clothes; a 2017 pilot offered free products at schools and food banks, with plans to
make it permanent. England and U.S. efforts to remove tampon taxes have had mixed progress. Evolutionary explanations suggest overt menstruation reflects the
demands of a thick endometrium; humans
</item 9>

<item 10>
Menstruation
Menstrual products ( also called `` feminine hygiene '' products ) are made to absorb or catch menstrual blood . A number of different products are available -
some are disposable , some are reusable . Where women can afford it , items used to absorb or catch menses are usually commercially manufactured products .
Disposable products Disposable sanitary napkin Tampon in plastic applicator Sanitary napkins ( also called sanitary towels or pads ) -- Rectangular pieces of
material worn attached to the underwear to absorb menstrual flow , often with an adhesive backing to hold the pad in place . Disposable pads may contain wood
pulp or gel products , usually with a plastic lining and bleached . Tampons -- Disposable cylinders of treated rayon / cotton blends or all - cotton fleece ,
usually bleached , that are inserted into the vagina to absorb menstrual flow . Disposable menstrual cups made of soft plastic -- A firm , flexible cup - shaped
device worn inside the vagina to collect menstrual flow . Reusable products Menstrual cup Cloth menstrual pad Menstrual cups -- A firm , flexible bell - shaped
device worn inside the vagina to collect menstrual flow . Menstrual cups are usually made of silicone and can last 5 years or longer .
</item 10>

<item 11>
Menstruation
Secular culture Anthropologists , Lock and Nguyen ( 2010 ) , have noted that the heavy medicalization of the reproductive life - stages of women in the West ,
mimic power structures that are deemed , in other cultural practices , to function as a form of `` social control '' . Medicalization of the stages of women 's
lives , such as birth and menstruation , has enlivened a feminist perspective that investigates the social implications of biomedicine 's practice . `` ( C )
ultural analysis of reproduction ... attempts to show how women ... exhibit resistance and create dominant alternative meanings about the body and reproduction
to those dominant among the medical profession . '' Other In some parts of South Asia , women are isolated during menstruation . In 2005 , in Nepal , the
Supreme Court abolished the practice of chhaupadi , keeping women in cow - sheds during menstruation . Sexual activity Sexual intercourse during menstruation
does not cause damage in and of itself , but the woman 's body is more vulnerable during this time .
</item 11>

<item 12>
The excerpt is a bibliography on menstruation, covering herbal remedies, menstrual blood and vaginal physiology, iron-deficiency anemia, abnormal bleeding
terminology, functional hypothalamic amenorrhea and women’s health, biomedical perspectives, and a 2005 menstruation-related ruling. It cites journal articles,
books, and sources including WebMD, Scientific American, and BBC News.
</item 12>

<item 13>
Menstruation
Scotland is the first country to ban period poverty . In 2015 a petition was put forward in England seeking the elimination of the 5 % `` tampon tax '' . The
government voted in favour but it has yet to be implemented due to Brexit complications . In England , one in ten women between 14 and 21 can not afford
menstrual management products . In the United States , nine states have eliminated the tampon tax , and seven states have introduced legislation . In January
2018 , California rejected a proposal to eliminate tampon tax . Evolution All female placental mammals have a uterine lining that builds up when the animal is
fertile , but it is dismantled when the animal is infertile . Most female mammals have an estrous cycle , yet only primates ( including humans ) , several
species of bats , and elephant shrews have a menstrual cycle . ( Killer whales , Orcinus orca , are one of the few species to experience menopause . ) Some
anthropologists have questioned the energy cost of rebuilding the endometrium every fertility cycle .
</item 13>

<item 14>
The excerpt lists sources related to menstruation, including research in *Human Reproduction* (2007), WHO information on female genital mutilation risks, Mayo
Clinic and NHS guidance on delaying periods with birth control, and a Discovery Health discussion of whether monthly periods are necessary. It also begins a
2007 citation by Amy Lind and Stephanie Brzuzy.
</item 14>

<item 15>
The references cover menstruation’s cultural and social dimensions, including whether it is obsolete, its role in human sexuality and cultural origins, and
whether menstrual synchrony exists. They include PMID 8693059 and Howie and Shail’s *Menstruation: A Cultural History* (2005).
</item 15>

<item 16>
The excerpt is a list of references on menstruation and menstrual hygiene, including a 1971 breastfeeding study and reports on school hygiene in Ethiopia,
Uganda, South Sudan, Tanzania, and Zimbabwe. It also cites research on rural women and girls in Laos, a resource by WaterAid, and broader works on menstrual
consciousness, religion, and medical anthropology.
</item 16>

<item 17>
Menstruation
The egg is released from an ovary around day fourteen in the cycle ; the thickened lining of the uterus provides nutrients to an embryo after implantation . If
pregnancy does not occur , the lining is released in what is known as menstruation . Contents ( hide ) 1 Onset and frequency 2 Health effects 2.1 Cramps 2.2
Mood and behavior 2.3 Bleeding 2.4 Menstrual disorders 3 Ovulation suppression 3.1 Birth control 3.2 Breastfeeding 4 Menstrual management 4.1 Disposable
products 4.2 Reusable products 4.3 Non-commercial items 5 Society and culture 5.1 Traditions and taboos 5.1. 1 Islam 5.1. 2 Judaism 5.1. 3 Hinduism 5.1. 4
Christianity 5.1. 5 Secular culture 5.1.
</item 17>

<item 18>
Menstruation
Instead , they use materials found in the environment or other improvised materials . Absorption materials that may be used by women who can not afford anything
else include : sand , ash , small hole in earth , cloth , whole leaf , leaf fibre ( such as water hyacinth , banana , papyrus , cotton fibre ) , paper ( toilet
paper , re-used newspaper , pulped and dried paper ) , animal pelt e.g. goat skin , double layer of underwear , skirt or sari . Society and culture Amra Padatik
India , celebration of Menstrual Hygiene Day in India Traditions and taboos Main article : Culture and menstruation Further information : Menstrual taboo Many
religions have menstruation - related traditions . Islam Islam prohibits sexual contact with women during menstruation in the 2nd chapter of the Quran . Women
are exempted from Salah ( prayer ) . They are also prohibited from fasting and obligatory fasts of Ramadan are to be performed during other days . During menses
pilgrimages are allowed ; however , circumambulation of the Kaaba is prohibited and is to be performed during other times .
</item 18>

<item 19>
Menstruation
Vaginal pH is higher and thus less acidic than normal , the cervix is lower in its position , the cervical opening is more dilated , and the uterine endometrial
lining is absent , thus allowing organisms direct access to the bloodstream through the numerous blood vessels that nourish the uterus . All these conditions
increase the chance of infection during menstruation . Education Menstruation education is frequently taught in combination with sex education in the US ,
although one study suggests that girls would prefer their mothers to be the primary source of information about menstruation and puberty . A Nigerian study
showed the following breakdown in menstruation education : `` parents of 56.1 % , friends of 53.18 % , books of 45.56 % , teachers of 44.15 % , internet of
45.19 % , and health centers of 54.14 % '' held the most influence in terms of menstruation education . Information about menstruation is often shared among
friends and peers , which may promote a more positive outlook on puberty . The quality of menstrual education in a society determines the accuracy of people 's
understanding of the process .
</item 19>

<item 20>
Menstruation
Some anthropologists have questioned the energy cost of rebuilding the endometrium every fertility cycle . However , anthropologist Beverly Strassmann has
proposed that the energy savings of not having to continuously maintain the uterine lining more than offsets energy cost of having to rebuild the lining in the
next fertility cycle , even in species such as humans where much of the lining is lost through bleeding ( overt menstruation ) rather than reabsorbed ( covert
menstruation ) . Many have questioned the evolution of overt menstruation in humans and related species , speculating on what advantage there could be to losing
blood associated with dismantling the endometrium , rather than absorbing it , as most mammals do . Humans do , in fact , reabsorb about two - thirds of the
endometrium each cycle . Strassmann asserts that overt menstruation occurs not because it is beneficial in itself . Rather , the fetal development of these
species requires a more developed endometrium , one which is too thick to reabsorb completely . Strassman correlates species that have overt menstruation to
those that have a large uterus relative to the adult female body size .
</item 20>
=== END ITEM id=2a1c511f038a5e7d ===
