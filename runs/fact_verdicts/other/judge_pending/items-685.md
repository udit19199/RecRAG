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

=== ITEM id=93d747c5fe94b0c9 ===
Gold sentences and facts:
Sentence 0: Transcription occurs in the cell nucleus , where the DNA is held . The DNA structure of the cell is made up of two helixes made up of sugar and phosphate held together by hydrogen bonds between the bases of opposite strands . The sugar and the phosphate in each strand are joined together by stronger phosphodiester covalent bonds . The DNA is `` unzipped '' ( disruption of hydrogen bonds between different single strands ) by the enzyme helicase , leaving the single nucleotide chain open to be copied . RNA polymerase reads the DNA strand from the 3 - prime ( 3 ' ) end to the 5 - prime ( 5 ' ) end , while it synthesizes a single strand of messenger RNA in the 5 ' - to - 3 ' direction . The general RNA structure is very similar to the DNA structure , but in RNA the nucleotide uracil takes the place that thymine occupies in DNA . The single strand of mRNA leaves the nucleus through nuclear pores , and migrates into the cytoplasm .
  Fact 0.0: Transcription occurs in the cell nucleus.
  Fact 0.1: The DNA is held in the cell nucleus.
  Fact 0.2: The DNA structure of the cell is made up of two helixes.
  Fact 0.3: Each helix of the DNA structure is made up of sugar and phosphate.
  Fact 0.4: The two helixes of the DNA structure are held together by hydrogen bonds between the bases of opposite strands.
  Fact 0.5: The sugar and the phosphate in each strand of DNA are joined together by phosphodiester covalent bonds.
  Fact 0.6: The phosphodiester covalent bonds are stronger than the hydrogen bonds.
  Fact 0.7: The DNA is "unzipped" by the enzyme helicase.
  Fact 0.8: The unzipping of the DNA is disruption of hydrogen bonds between different single strands.
  Fact 0.9: Unzipping the DNA leaves the single nucleotide chain open to be copied.
  Fact 0.10: RNA polymerase reads the DNA strand from the 3' end to the 5' end.
  Fact 0.11: While reading the DNA strand, RNA polymerase synthesizes a single strand of messenger RNA.
  Fact 0.12: RNA polymerase synthesizes the messenger RNA in the 5' to 3' direction.
  Fact 0.13: The general RNA structure is very similar to the DNA structure.
  Fact 0.14: In RNA, the nucleotide uracil takes the place that thymine occupies in DNA.
  Fact 0.15: The single strand of messenger RNA leaves the nucleus through nuclear pores.
  Fact 0.16: The single strand of messenger RNA migrates into the cytoplasm.

Retrieved items:
<item 1>
Protein biosynthesis
( P - bodies ) alternative splicing microRNA Translational Post-translational reversible irreversible Influential people François Jacob Jacques Monod Proteins
Processes Protein biosynthesis Post-translational modification Protein folding Protein targeting Proteome Protein methods Structures Protein structure Protein
structural domains Proteasome Types List of types of proteins List of proteins Membrane protein Globular protein Globulin Albumin Fibrous protein Proteins : key
methods of study Experimental Protein purification Green fluorescent protein Western blot Protein immunostaining Protein sequencing Gel electrophoresis /
Protein electrophoresis Protein immunoprecipitation Peptide mass fingerprinting / Protein mass spectrometry Dual - polarization interferometry Microscale
thermophoresis Chromatin immunoprecipitation Surface plasmon resonance Isothermal titration calorimetry X-ray crystallography Protein NMR Cryo - electron
microscopy Freeze - fracture electron microscopy Bioinformatics Protein structure prediction Protein -- protein docking Protein structural alignment Protein
ontology Protein -- protein interaction prediction Assay Enzyme assay Protein assay Secretion assay Display techniques Bacterial display mRNA display Phage
display Ribosome display Yeast display Super-resolution microscopy Photoactivated localization microscopy Vertico SMI Metabolism portal Retrieved from ``
https://en.wikipedia.org/w/index.
</item 1>

<item 2>
Protein biosynthesis
Protein will often be synthesized directly from genes by translating mRNA . However , when a protein must be available on short notice or in large quantities ,
a protein precursor is produced . A proprotein is an inactive protein containing one or more inhibitory peptides that can be activated when the inhibitory
sequence is removed by proteolysis during posttranslational modification . A preprotein is a form that contains a signal sequence ( an N - terminal signal
peptide ) that specifies its insertion into or through membranes , i.e. , targets them for secretion . The signal peptide is cleaved off in the endoplasmic
reticulum . Preproproteins have both sequences ( inhibitory and signal ) still present . In protein synthesis , a succession of tRNA molecules charged with
appropriate amino acids are brought together with an mRNA molecule and matched up by base - pairing through the anti-codons of the tRNA with successive codons
of the mRNA . The amino acids are then linked together to extend the growing protein chain , and the tRNAs , no longer carrying amino acids , are released .
</item 2>

<item 3>
Protein biosynthesis
This whole complex of processes is carried out by the ribosome , formed of two main chains of RNA , called ribosomal RNA ( rRNA ) , and more than 50 different
proteins . The ribosome latches onto the end of an mRNA molecule and moves along it , capturing loaded tRNA molecules and joining together their amino acids to
form a new protein chain . Protein biosynthesis , although very similar , is different for prokaryotes and eukaryotes . Contents ( hide ) 1 Transcription 2
Translation 3 Events during or following protein translation 4 See also 5 References 6 External links Transcription ( edit ) Main article : Transcription (
genetics ) Diagram showing the process of transcription Phenomena of RNA synthesis from DNA template In transcription an mRNA chain is generated , with one
strand of the DNA double helix in the genome as a template . This strand is called the template strand . Transcription can be divided into 3 stages : initiation
, elongation , and termination , each regulated by a large number of proteins such as transcription factors and coactivators that ensure that the correct gene
is transcribed . Transcription occurs in the cell nucleus , where the DNA is held .
</item 3>

<item 4>
Protein biosynthesis
Transcription occurs in the cell nucleus , where the DNA is held . The DNA structure of the cell is made up of two helixes made up of sugar and phosphate held
together by hydrogen bonds between the bases of opposite strands . The sugar and the phosphate in each strand are joined together by stronger phosphodiester
covalent bonds . The DNA is `` unzipped '' ( disruption of hydrogen bonds between different single strands ) by the enzyme helicase , leaving the single
nucleotide chain open to be copied . RNA polymerase reads the DNA strand from the 3 - prime ( 3 ' ) end to the 5 - prime ( 5 ' ) end , while it synthesizes a
single strand of messenger RNA in the 5 ' - to - 3 ' direction . The general RNA structure is very similar to the DNA structure , but in RNA the nucleotide
uracil takes the place that thymine occupies in DNA . The single strand of mRNA leaves the nucleus through nuclear pores , and migrates into the cytoplasm .
</item 4>

<item 5>
Protein biosynthesis
at 22 : 32 . Text is available under the Creative Commons Attribution - ShareAlike License ; additional terms may apply . By using this site , you agree to the
Terms of Use and Privacy Policy . Wikipedia ® is a registered trademark of the Wikimedia Foundation , Inc. , a non-profit organization . About Wikipedia
</item 5>

<item 6>
Protein biosynthesis
Jump up ^ Alberts , Bruce . Molecular Biology of the Cell , 5e . New York : Garland Science , 2008 . External links ( edit ) Interactive Java simulation of
transcription initiation . From Center for Models of Life at the Niels Bohr Institute . A website focused primarily on Protein Synthesis . Protein primary
structure and posttranslational modifications General Peptide bond Protein biosynthesis Proteolysis Racemization N-O acyl shift N terminus Acetylation
Carbamylation Formylation Glycation Methylation Myristoylation ( Gly ) C terminus Amidation Glycosyl phosphatidylinositol ( GPI ) O - methylation Detyrosination
Single specific AAs Serine / Threonine Phosphorylation Dephosphorylation Glycosylation Methylidene - imidazolone ( MIO ) formation Tyrosine Phosphorylation
Dephosphorylation Sulfation Porphyrin ring linkage Adenylylation Flavin linkage Topaquinone ( TPQ ) formation Detyrosination Cysteine Palmitoylation Prenylation
Aspartate Succinimide formation Glutamate Carboxylation Methylation
</item 6>

<item 7>
Protein biosynthesis
The termini and side - chains of the polypeptide may be subjected to post-translational modification . These modifications may be required for correct cellular
localisation or the natural function of the protein . During and after synthesis , polypeptide chains often fold to assume , so called , native secondary and
tertiary structures . This is known as protein folding and is typically required for the natural function of the protein . See also ( edit ) Central dogma of
molecular biology Cistron Gene expression Genetic code Operon Peptide synthesis Protein production References ( edit ) Jump up ^ Kafri M , Metzl - Raz E , Jona
G , Barkai N. 2016 . The Cost of Protein Production . Cell Rep 14 : 22 -- 31 . https://dx.doi.org/10.1016/j.celrep.2015.12.015 ^ Jump up to : Alberts , Bruce (
2002 ) . Molecular biology of the cell . New York : Garland Science . p. 760 . ISBN 0 - 8153 - 3218 - 1 . Jump up ^ Alberts , Bruce .
</item 7>

<item 8>
Protein biosynthesis
Protein biosynthesis - wikipedia Protein biosynthesis Jump to : navigation , search RNA is transcribed in the nucleus ; once completely processed , it is
transported to the cytoplasm and translated by the ribosome ( shown in very pale grey behind the tRNA ) . Protein synthesis is the process whereby biological
cells generate new proteins ; it is balanced by the loss of cellular proteins via degradation or export . Translation , the assembly of amino acids by ribosomes
, is an essential part of the biosynthetic pathway , along with generation of messenger RNA ( mRNA ) , aminoacylation of transfer RNA ( tRNA ) ,
co-translational transport , and post-translational modification . Protein biosynthesis is strictly regulated at multiple steps . They are principally during
transcription ( phenomena of RNA synthesis from DNA template ) and translation ( phenomena of amino acid assembly from RNA ) . The cistron DNA is transcribed
into the first of a series of RNA intermediates . The last version is used as a template in synthesis of a polypeptide chain . Protein will often be synthesized
directly from genes by translating mRNA .
</item 8>

<item 9>
Protein biosynthesis
The first product of transcription differs in prokaryotic cells from that of eukaryotic cells , as in prokaryotic cells the product is mRNA , which needs no
post-transcriptional modification , whereas , in eukaryotic cells , the first product is called primary transcript , that needs post-transcriptional
modification ( capping with 7 - methyl - guanosine , tailing with a poly A tail ) to give hnRNA ( heterogeneous nuclear RNA ) . hnRNA then undergoes splicing of
introns ( noncoding parts of the gene ) via spliceosomes to produce the final mRNA . Translation ( edit ) Main article : Translation ( biology ) Diagram showing
the process of translation Diagram showing the translation of mRNA and the synthesis of proteins by a ribosome Phenomena of amino acid assembly from RNA . The
synthesis of proteins from RNA is known as translation . In eukaryotes , translation occurs in the cytoplasm , where the ribosomes are located . Ribosomes are
made of a small and large subunit that surround the mRNA .
</item 9>

<item 10>
Protein biosynthesis
Ribosomes are made of a small and large subunit that surround the mRNA . In translation , messenger RNA ( mRNA ) is decoded to produce a specific polypeptide
according to the rules specified by the trinucleotide genetic code . This uses an mRNA sequence as a template to guide the synthesis of a chain of amino acids
that form a protein . Translation proceeds in four phases : activation , initiation , elongation , and termination ( all describing the growth of the amino acid
chain , or polypeptide that is the product of translation ) . In activation , the correct amino acid ( AA ) is joined to the correct transfer RNA ( tRNA ) .
While this is not , in the technical sense , a step in translation , it is required for translation to proceed . The AA is joined by its carboxyl group to the 3
' OH of the tRNA by an ester bond . When the tRNA has an amino acid linked to it , it is termed `` charged '' . Initiation involves the small subunit of the
ribosome binding to 5 ' end of mRNA with the help of initiation factors ( IF ) , other proteins that assist the process .
</item 10>
=== END ITEM id=93d747c5fe94b0c9 ===

=== ITEM id=c1ec19794e71fe9b ===
Gold sentences and facts:
Sentence 0: The states that have legislatively adopted stand - your - ground laws are Alabama , Alaska , Arizona , Florida , Georgia , Idaho , Indiana , Iowa , Kansas , Kentucky , Louisiana , Michigan , Mississippi , Missouri , Montana , Nevada , New Hampshire , North Carolina , Oklahoma , Pennsylvania , South Carolina , South Dakota , Tennessee , Texas , Utah , West Virginia , and Wyoming .
  Fact 0.0: Alabama has legislatively adopted stand-your-ground laws.
  Fact 0.1: Alaska has legislatively adopted stand-your-ground laws.
  Fact 0.2: Arizona has legislatively adopted stand-your-ground laws.
  Fact 0.3: Florida has legislatively adopted stand-your-ground laws.
  Fact 0.4: Georgia has legislatively adopted stand-your-ground laws.
  Fact 0.5: Idaho has legislatively adopted stand-your-ground laws.
  Fact 0.6: Indiana has legislatively adopted stand-your-ground laws.
  Fact 0.7: Iowa has legislatively adopted stand-your-ground laws.
  Fact 0.8: Kansas has legislatively adopted stand-your-ground laws.
  Fact 0.9: Kentucky has legislatively adopted stand-your-ground laws.
  Fact 0.10: Louisiana has legislatively adopted stand-your-ground laws.
  Fact 0.11: Michigan has legislatively adopted stand-your-ground laws.
  Fact 0.12: Mississippi has legislatively adopted stand-your-ground laws.
  Fact 0.13: Missouri has legislatively adopted stand-your-ground laws.
  Fact 0.14: Montana has legislatively adopted stand-your-ground laws.
  Fact 0.15: Nevada has legislatively adopted stand-your-ground laws.
  Fact 0.16: New Hampshire has legislatively adopted stand-your-ground laws.
  Fact 0.17: North Carolina has legislatively adopted stand-your-ground laws.
  Fact 0.18: Oklahoma has legislatively adopted stand-your-ground laws.
  Fact 0.19: Pennsylvania has legislatively adopted stand-your-ground laws.
  Fact 0.20: South Carolina has legislatively adopted stand-your-ground laws.
  Fact 0.21: South Dakota has legislatively adopted stand-your-ground laws.
  Fact 0.22: Tennessee has legislatively adopted stand-your-ground laws.
  Fact 0.23: Texas has legislatively adopted stand-your-ground laws.
  Fact 0.24: Utah has legislatively adopted stand-your-ground laws.
  Fact 0.25: West Virginia has legislatively adopted stand-your-ground laws.
  Fact 0.26: Wyoming has legislatively adopted stand-your-ground laws.

Retrieved items:
<item 1>
Stand-your-ground law
Before passage of the law , Miami police chief John F. Timoney called the law unnecessary and dangerous in that `` ( w ) hether it 's trick - or - treaters or
kids playing in the yard of someone who does n't want them there or some drunk guy stumbling into the wrong house , you 're encouraging people to possibly use
deadly physical force where it should n't be used . '' This goes against the counter argument stating that implementing a duty - to - retreat places the safety
of the criminal above a victim 's own life . In Florida , a task force examining the law heard testimony that the law is `` confusing '' . Those testifying to
the task force include Buddy Jacobs , a lawyer representing the Florida Prosecuting Attorney 's Association . Jacobs recommended the law 's repeal , feeling
that modifying the law would not fix its problems . Florida governor Rick Scott plans his own investigation into the law .
</item 1>

<item 2>
Stand-your-ground law
Jump up ^ Eaton , Daysha ( 2013 - 06 - 20 ) . `` Parnell Signs Bills , Resolutions Supporting Gun Rights Alaska Public Media '' . Alaskapublic.org . Retrieved
August 23 , 2014 . ^ Jump up to : Martosko , David ( April 1 , 2012 ) `` ' Stand your ground ' laws not just GOP policy , records show '' The Daily Caller .
Retrieved April 3 , 2012 . Jump up ^ `` Title XLVI Chapter 776 : JUSTIFIABLE USE OF FORCE '' . The 2013 Florida Statutes . The Florida Legislature . Retrieved
April 15 , 2014 . Jump up ^ NRA - ILA . `` NRA - ILA Iowa : Governor Branstad Expands the Second Amendment Rights of Gun Owners Across Iowa '' . NRA - ILA .
Retrieved 2017 - 04 - 14 . Jump up ^ `` States That Have Stand Your Ground Laws '' . FindLaw . Retrieved 6 October 2014 . Jump up ^ Bott , Kurt Erickson ,
Celeste .
</item 2>

<item 3>
Stand-your-ground law
States that have adopted stand - your - ground , but limit it to only when a person is within their vehicle , are North Dakota , Ohio , and Wisconsin . The
states that have castle doctrine only with the duty to retreat in public are Arkansas , Connecticut , Delaware , Maine , Maryland , Massachusetts , Minnesota ,
Nebraska , New York , New Jersey , and Rhode Island . This means that people can use deadly force in their home , car , or other form of abode but have to
retreat in public . Controversy ( edit ) Stand - your - ground laws are frequently criticized and called `` shoot first '' laws by critics , including the Brady
Campaign to Prevent Gun Violence . In Florida , self - defense claims tripled in the years following enactment . The law 's critics argue that Florida 's law
makes it very difficult to prosecute cases against individuals who shoot others and then claim self - defense . The shooter can argue that he felt threatened ,
and in most cases , the only witness who could have argued otherwise is the deceased .
</item 3>

<item 4>
Stand-your-ground law
smartgunlaws.org . Retrieved 2017 - 01 - 12 . Jump up ^ Penal Code § § 197 , 198.5 , Legislative Counsel , State of California , retrieved April 3 , 2012 Jump
up ^ `` CALCRIM No. 505 . Justifiable Homicide '' . CaliforniaJuryInstructions.Net . January 2006 . Retrieved April 3 , 2012 . Jump up ^ People v. Toler , 9 P.
3d 341 ( Colo . 2000 ) Jump up ^ Cassels v. People , 92 P. 3d 951 ( Colo . 2004 ) Jump up ^ `` Virginia Concealed Carry Permit Information '' . USA Carry .
Retrieved September 10 , 2013 . ^ Jump up to : `` Florida ' Stand Your Ground ' law could complicate Trayvon Martin teen shooting case '' . MSNBC . March 20 ,
2012 . Retrieved March 21 , 2012 . Jump up ^ `` Deaths Nearly Triple Since ' Stand Your Ground ' Enacted '' . CBS Miami .
</item 4>

<item 5>
Stand-your-ground law
Jump up ^ Coleman , Christina . `` Kill At Will : Stand Your Ground Laws Contribute To 600 Additional Homicides A Year ( DETAILS ) '' . Retrieved 1 December
2014 . Jump up ^ Roberts , Joshua ( Winter 2012 ) . `` Deadly Force and the Right of Self - Defense Stand Your Ground Laws '' . Forensic Examiner -- via
ProQuest . Jump up ^ Chamlin , Mitchell B. ; Krajewski , Andrea E. ( 29 December 2015 ) . `` Use of Force and Home Safety : An Impact Assessment of Oklahoma 's
'' . Deviant Behavior : 1 -- 9 . doi : 10.1080 / 01639625.2015. 1012027 . Jump up ^ Gius , Mark ( September 2016 ) . `` The relationship between stand - your -
ground laws and crime : A state - level analysis '' . The Social Science Journal . 53 ( 3 ) : 329 -- 338 . doi : 10.1016 / j. soscij. 2016.01. 001 .
</item 5>

<item 6>
Stand-your-ground law
Contents ( hide ) 1 United States 1.1 Laws 1.2 Controversy 1.3 Racial disparity 1.4 Crime 2 Other jurisdictions 2.1 England and Wales 2.2 Czech Republic 2.3
Germany 2.4 Ireland 3 See also 4 References 5 Further reading United states ( edit ) Laws ( edit ) Stand your ground law by US jurisdiction Stand - your -
ground law Stand - your - ground in practice Stand - your - ground from within one 's vehicle Castle doctrine only ; duty to retreat in public Duty to retreat
The states that have legislatively adopted stand - your - ground laws are Alabama , Alaska , Arizona , Florida , Georgia , Idaho , Indiana , Iowa , Kansas ,
Kentucky , Louisiana , Michigan , Mississippi , Missouri , Montana , Nevada , New Hampshire , North Carolina , Oklahoma , Pennsylvania , South Carolina , South
Dakota , Tennessee , Texas , Utah , West Virginia , and Wyoming . The states that have adopted stand - your - ground in practice , either through case law /
precedent , jury instructions or by other means , are California , Colorado , Illinois , New Mexico , Oregon , Virginia , and Washington .
</item 6>

<item 7>
Stand-your-ground law
Florida governor Rick Scott plans his own investigation into the law . In a July 16 , 2013 speech in the wake of the jury verdict acquitting George Zimmerman of
charges stemming from the shooting death of Trayvon Martin , Attorney General Eric Holder criticized stand - your - ground laws as `` senselessly expand ( ing )
the concept of self - defense and sow ( ing ) dangerous conflict in our neighborhoods . '' The defendant , George Zimmerman , claims he was restrained at the
time of the shooting , thus allowing no option for retreat and making ' stand your ground ' irrelevant to the case . Florida 's legislature is currently
considering a bill that would allow people to show a gun or fire a warning shot during a confrontation without drawing a lengthy prison sentence . There is a
bill moving through Republican legislature that would require the prosecution to prove that the defendant 's use of self - defense is not valid . If this passes
, prosecutors will have to try a case twice at a hearing and a trial which would make it easier for defendants to argue against prosecution on the basis of
their fears .
</item 7>

<item 8>
Stand-your-ground law
`` 5 Disturbing Facts About The State Of Stand Your Ground '' . Retrieved 1 December 2014 . Jump up ^ `` Is There Racial Bias in `` Stand Your Ground '' Laws ?
`` . Jump up ^ Ackermann , Nicole ; Goodman , Melody S. ; Gilbert , Keon ; Arroyo - Johnson , Cassandra ; Pagano , Marcello ( October 2015 ) . `` Race , law ,
and health : Examination of ' Stand Your Ground ' and defendant convictions in Florida '' . Social Science & Medicine . 142 : 194 -- 201 . doi : 10.1016 / j.
socscimed. 2015.08. 012 . Jump up ^ Crane - Murdoch , Sierra ( February 22 , 2013 ) . `` On Indian Land , Criminals Can Get Away With Almost Anything '' . The
Atlantic . Jump up ^ `` The Science of Gun Policy '' . Morral , Andrew R. , Ramchand , Rajeev , Smart , Rosanna , Gresenz , Carole Roan , Cherney , Samantha ,
Nicosia , Nancy . 2018 .
</item 8>

<item 9>
Stand-your-ground law
Vital Statistics , found a significant increase in homicide and injury of whites , especially white males . They also analyzed data from the Health Care
Utilization Project , which revealed significantly increased rates of emergency room visits and hospital discharges related to gun injuries in states which
enacted these laws . In a 2007 National District Attorneys Association symposium , numerous concerns were voiced that the law could increase crime . This
included criminals using the law as a defense for their crimes , more people carrying guns , and that people would not feel safe if they felt that anyone could
use deadly force in a conflict . The report also noted that the misinterpretation of clues could result in use of deadly force when there was , in fact , no
danger . The report specifically notes that racial and ethnic minorities could be at greater risk because of negative stereotypes . Florida 's stand - your -
ground law went into effect on October 1 , 2005 . Florida state representative Dennis Baxley , an author of the law , said that the violent crime rate has
dropped since the enactment of the law , though he said there may be many reasons for the change . Others have argued that the law may lead to an increase in
crime .
</item 9>

<item 10>
Stand-your-ground law
Although police officers make up for additional homicides , they are justified . These are not classified as murder because the officers are acting in the line
of duty . Police are not required to retreat when acting in the line of duty . A 2015 study found that the adoption of Oklahoma 's stand - your - ground law was
associated with a decrease in residential burglaries , but also that the law had `` the unintended consequence of increasing the number of non-residential
burglaries . '' In 2016 , Mark Gius published a study that found that stand - your - ground laws were not associated with lower crime rates . A widely reported
2016 study in the Journal of the American Medical Association compared homicide rates in Florida following the passage of its `` stand your ground '' self -
defense law to the rates in four control states , New Jersey , New York , Ohio and Virginia , which have no similar laws . It found that the law was associated
with a 24.4 % increase in homicide and a 31.6 % increase in firearm - related homicide , but no change in rates of suicide or suicide by firearm , between 2005
and 2014 .
</item 10>

<item 11>
Stand-your-ground law
The law relating to Native Americans has caused controversy due to the fact that state law supersedes reservation / tribal law . If a tribal member uses self -
defense on their reservation , they will be protected in tribal court . This would not necessarily be the case if it was handled in federal court due to the
state having different self - defense laws than the reservation . In other words , tribe members are protected in one place , but not the other . Due to the
Supreme Court case Oliphant v. Suquamish in 1978 , tribes were stripped of the right to arrest and prosecute non-Indians who commit crimes on Indian land .
Crime ( edit ) A 2018 RAND Corporation overview of existing research concluded that `` there is moderate evidence that stand - your - ground laws may increase
homicide rates and limited evidence that the laws increase firearm homicides in particular . '' Justifiable homicides have been found to have increased by 8
percent in states with stand - your - ground laws .
</item 11>

<item 12>
Stand-your-ground law
The castle doctrine is an exception to this . It gives immunity from liability to individuals who acted in self - defense in the home even if they could have
safely retreated from the threat and failed to do so . The duty to retreat is a legal requirement in some jurisdictions that a threatened person can not stand
one 's ground and apply lethal force in self - defense , but must retreat to a place of safety instead . Deadly force or lethal force is force with the intent
of serious bodily injury or death to another person . In most jurisdictions it is only accepted under conditions of extreme necessity and last resort . Stand -
your - ground laws eliminate the retreat requirement at any location the defendant has a legal right to be , though this varies from state to state .
</item 12>

<item 13>
Stand-your-ground law
The law was introduced in response to DPP v. Padraig Nally . A person who uses such force as is permitted by section 2 in the circumstances referred to in that
section shall not be liable in tort with respect to any injury , loss or damage arising from the use of such force . The force used is only such as is
reasonable in the circumstances as he or she believes them to be -- ( i ) to protect himself or herself or another person present in the dwelling from injury ,
assault , detention or death caused by a criminal act , ( ii ) to protect his or her property or the property of another person from appropriation , destruction
or damage caused by a criminal act , or ( iii ) to prevent the commission of a crime or to effect , or assist in effecting , a lawful arrest . It does not
matter whether the person using the force had a safe and practicable opportunity to retreat from the dwelling before using the force concerned . This law does
not apply to force used against a member of An Garda Siochána ( Irish Police ) or anyone assisting them , or a person lawfully performing a function authorised
by or under any enactment .
</item 13>

<item 14>
Stand-your-ground law
Others have argued that the law may lead to an increase in crime . Violent crime data for 1995 -- 2015 has been published by the Florida Department of Law
Enforcement . In 2012 , a study was published which found that after the Joe Horn shooting controversy in 2007 publicized Texas ' stand - your - ground law ,
burglaries decreased significantly in Houston , but not in Dallas , over a 20 - month period . A 2013 study in the Journal of Human Resources claims that Stand
Your Ground laws in states across the U.S. contribute to 600 additional homicides a year . According to Mark Hoestra , co-author of the study : `` We asked what
happened to homicide rates in states that passed these laws between 2000 and 2010 , compared to other states over the same time period . We found that homicide
rates in states with a version of the Stand Your Ground law increased by an average of 8 percent over states without it -- which translates to roughly 600
additional homicides per year . These homicides are classified by police as criminal homicides , not as justifiable homicides . '' Although police officers make
up for additional homicides , they are justified .
</item 14>

<item 15>
Stand-your-ground law
CBS Miami . 2011 - 03 - 20 . Retrieved March 23 , 2012 . Jump up ^ Goodnough , Abby . `` Florida Expands Right to Use Deadly Force in Self - Defense '' . The
New York Times . nytimes.com . Retrieved March 23 , 2012 . Jump up ^ Goodman , Howard . `` NRA 's Behind - the - Scenes Campaign Encouraged ' Stand Your Ground
' Adoption '' . Florida Center for Investigative Reporting . fcir.org . Retrieved March 23 , 2012 . Jump up ^ Carmon , Irin ( March 20 , 2014 ) . `` Can Women
Stand Their Ground ? Depends On the Target '' . MSNBC . ^ Jump up to : `` Trayvon Martin case : Florida task force told ' stand your ground ' law confusing '' .
TheGrio. April 6 , 2012 . Retrieved April 6 , 2012 . Jump up ^ Holder , Eric . `` Remarks as Prepared for Delivery by Attorney General Eric Holder at the NAACP
Annual Convention '' ( PDF ) .
</item 15>

<item 16>
Stand-your-ground law
Stand - your - ground law - wikipedia Stand - your - ground law Jump to : navigation , search `` Stand your ground '' redirects here . For other uses , see
Stand Your Ground ( disambiguation ) . A stand - your - ground law ( sometimes called `` line in the sand '' or `` no duty to retreat '' law ) is a
justification in a criminal case , whereby defendants can `` stand their ground '' and use force without retreating , in order to protect and defend themselves
or others against threats or perceived threats . An example is where there is no duty to retreat from any place where they have a lawful right to be , and that
they may use any level of force if they reasonably believe the threat rises to the level of being an imminent and immediate threat of serious bodily harm and or
death . One case describes `` the ' stand your ground ' law ... a person has a right to expect absolute safety in a place they have a right to be , and may use
deadly force to repel an unlawful intruder . ''
</item 16>

<item 17>
Stand-your-ground law
Justification using stand - your - ground laws may be limited when `` ( the defendant ) was engaged in illegal activities and not entitled to benefit from
provisions of the ' stand your ground ' law '' . This may be the case even if the illegal conduct the defendant was engaged in had nothing to do with the threat
which instigated his use of deadly force . For instance , using an illegally obtained weapon in self defense to avoid being robbed and beaten is not justified
by this law . The castle doctrine is a common law doctrine stating that persons have no duty to retreat in their home , or `` castle '' , and may use reasonable
force , including deadly force , to defend their property , person , or another . Outside of the abode , however , a person has a duty to retreat , if possible
, before using deadly force . Castle doctrine and `` stand - your - ground '' laws are acceptable defenses for people who have been charged with criminal
homicide . At common law , self - defense claims are not valid if the defendant could have safely retreated from danger ( duty to retreat ) . The castle
doctrine is an exception to this .
</item 17>

<item 18>
Stand-your-ground law
See also ( edit ) Jury nullification Proxemics , the study of human use of space and the effects that population density has on behavior , communication , and
social interaction Restorative justice References ( edit ) ^ Jump up to : Dawkins v. State , 252 P. 3d 214 ( Okla . 2011 ) Jump up ^ Randall , Mark ; DeBoer ,
Hendrick ( April 24 , 2012 ) . `` The Castle Doctrine and Stand - Your - Ground Law '' . Jump up ^ `` Duty to Retreat '' . Wikipedia . Jump up ^ Florida
Statutes Title XLVI Chapter 776 Jump up ^ Ala . Code 13A - 3 - 23 ( b ) : `` A person who is justified under subsection ( a ) in using physical force ,
including deadly physical force , and who is not engaged in an unlawful activity and is in any place where he or she has the right to be has no duty to retreat
and has the right to stand his ground . '' Jump up ^ Eaton , Daysha ( 2013 - 06 - 20 ) .
</item 18>

<item 19>
Stand-your-ground law
Economist John Lott says that states adopting stand - your - ground / castle doctrine laws reduced murder rates by 9 percent and overall violent crime by 11
percent , and that occurs even after accounting for a range of other factors such as national crime trends , law enforcement variables ( arrest , execution ,
and imprisonment rates ) , income and poverty measures , demographic changes , and the national average changes in crime rates from year - to - year and average
differences across states . One study found that the adoption of stand - your - ground laws caused a statistically significant increase in the raw homicide rate
, and had only a very small positive effect on deterrence of crime . The authors of the study were unable to determine what percentage of the increase was
justifiable homicide , due to the reporting of homicide to the FBI often lacking notation whether the homicide was justifiable or not . Another analysis of
stand - your - ground laws by economists at Georgia State University , using monthly data from the U.S. Vital Statistics , found a significant increase in
homicide and injury of whites , especially white males .
</item 19>

<item 20>
Stand-your-ground law
If the self - defense was excessive , its perpetrator is not to be punished if he exceeded on account of confusion , fear or terror . Nevertheless , due to the
low circulation of firearms in Germany the impact of this law is not all that strong . Also , if the self - defense results in bodily harm to the attacker ,
there will always be criminal proceedings , and German judges are known to be rather meticulous in looking for reasons to count the defense as excessive , and
the excess as not motivated by confusion , fear or terror . Ireland ( edit ) Under the terms of the Defence and the Dwelling Act , property owners or residents
are entitled to defend themselves with force , up to and including lethal force . Any individual who uses force against a trespasser is not guilty of an offense
if he or she honestly believes they were there to commit a criminal act and a threat to life . However , there is a further provision which requires that the
reaction to the intruder is such that another reasonable person in the same circumstances would likely employ it . This provision acts as a safeguard against
grossly disproportionate use of force , while still allowing a person to use force in nearly all circumstances .
</item 20>
=== END ITEM id=c1ec19794e71fe9b ===

=== ITEM id=8e26d415d4f0e604 ===
Gold sentences and facts:
Sentence 0:  He appeared in 57 films between 1919 and 1932.
  Fact 0.0: The person described appeared in 57 films.
  Fact 0.1: The person described appeared in 57 films between 1919 and 1932.
Sentence 1:  He also directed 54 films between 1920 and 1933, including one Harry Langdon short, two of the Tay Garnett- penned comedies Stan Laurel made for Joe Rock, and fifteen of the earliest entries in the Edgar Kennedy "Average Man" series.
  Fact 1.0: The person described directed 54 films.
  Fact 1.1: The person described directed these films between 1920 and 1933.
  Fact 1.2: The person's directed films include one Harry Langdon short.
  Fact 1.3: The person's directed films include two of the Tay Garnett-penned comedies Stan Laurel made for Joe Rock.
  Fact 1.4: The person's directed films include fifteen of the earliest entries in the Edgar Kennedy "Average Man" series.
Sentence 2: John Scott Biddle (1925–2008) was a foremost yachting cinematographer and lecturer, establishing a film-making career that spanned more than forty years.
  Fact 2.0: John Scott Biddle lived from 1925 to 2008.
  Fact 2.1: John Scott Biddle was a foremost yachting cinematographer.
  Fact 2.2: John Scott Biddle was a lecturer.
  Fact 2.3: John Scott Biddle established a film-making career.
  Fact 2.4: John Scott Biddle's film-making career spanned more than forty years.

Retrieved items:
<item 1>
John Biddle (Unitarian)
John Biddle or Bidle (born Wotton-under-Edge, Gloucestershire, England, 14 January 1615 – died 22 September 1662) was an influential English nontrinitarian, and
Unitarian.

 He is often called "the Father of English Unitarianism".
</item 1>

<item 2>
John Biddle (yachting cinematographer)
John Scott Biddle (1925–2008) was a foremost yachting cinematographer and lecturer, establishing a film-making career that spanned more than forty years.

 His films captured not only the technical aspects of sailing but also the human story in events as tranquil as a Nova Scotia cruise and as grand as the
America's Cup Races.
</item 2>

<item 3>
Dennis Fimple
Dennis Clarke Fimple (November 11, 1940 – August 23, 2002) was an American character actor.

 He appeared in a variety of TV shows including "Here Come the Brides", "Petticoat Junction", "Matt Houston", "M*A*S*H", "Centennial", "Simon & Simon", "Sledge
Hammer!

", "Knight Rider", "Quantum Leap" and "ER".

 He also had roles in films such as "Truck Stop Women" (1974), "The Apple Dumpling Gang" (1975), "Mackintosh and T.J." (1975), "Stay Hungry" (1976), "King Kong"
(1976), "The Shadow of Chikara" (1977), "Goin' South" (1978), "The Wild Women of Chastity Gulch" (1982) and "Maverick" (1994), and shared the lead in
"Bootleggers" (1974) and "Creature from Black Lake" (1976).
</item 3>

<item 4>
Edmund Mortimer (actor)
Edmund Mortimer (21 August 1874 – 21 May 1944) was an American actor and film director.

 He appeared in 251 films between 1913 and 1945.

 He also directed 23 films between 1918 and 1928.

 He was born in New York, New York and died in Los Angeles, California.
</item 4>

<item 5>
Alexander Butler
Alexander Butler was a British film director who made over sixty features and short films during the 1910s and 1920s including many for G.B. Samuelson's
production company.

 Butler directed several British films in Hollywood in 1920, where Samuelson had made an arrangement with Universal Pictures.

 Amongst his notable films are the Sherlock Holmes adaptation "The Valley of Fear" (1916) and the early British horror film "The Beetle" (1919).
</item 5>

<item 6>
John Biddle (United States Army general)
John Biddle (February 2, 1859 – January 18, 1936) was career United States Army officer who became superintendent of the United States Military Academy.
</item 6>

<item 7>
Nina, the Flower Girl
Nina, the Flower Girl is a lost 1917 silent drama film produced by D. W. Griffith through his Fine Arts Films and distributed by Triangle Film Corporation.

 The film starred Bessie Love, an up-and-coming ingenue actress.

 It also marked the final acting role for Elmer Clifton, who was by then moving on to directing full-time.
</item 7>

<item 8>
John Biddle (Michigan politician)
John Biddle (March 2, 1792 – August 25, 1859) was a delegate to the United States Congress from the Michigan Territory.
</item 8>

<item 9>
Charles John Biddle
Charles John Biddle (April 30, 1819 – September 28, 1873) was an American soldier, lawyer, congressman, and newspaper editor.
</item 9>

<item 10>
Kevin Brownlow
Kevin Brownlow (born 2 June 1938) is a British film historian, television documentary-maker, filmmaker, author, and film editor.

 Brownlow is best known for his work documenting the history of the silent era.

 Brownlow became interested in silent film at the age of eleven.

 This interest grew into a career spent documenting and restoring film.

 He has rescued many silent films and their history.

 His initiative in interviewing many largely forgotten, elderly film pioneers in the 1960s and 1970s preserved a legacy of early mass-entertainment cinema.

 Brownlow received an Academy Honorary Award at the 2nd Annual Governors Awards given by the Academy of Motion Picture Arts and Sciences on 13 November 2010.

 This was the first occasion on which an Academy Honorary Award was given to a film preservationist.
</item 10>

<item 11>
Biddle family
The American Biddle family of Philadelphia began when William Biddle (1630–1712) and Sarah Kempe (1634–1709), Quakers, emigrated from England to America in
1681, in part, to avoid religious persecution.

 Having acquired extensive rights to over 43000 acre of lands in Quaker West Jersey, they settled first at Burlington.

 Two third generation brothers, William Biddle, 3rd (1698–1756), and John Biddle (1707–1789), moved from Mount Hope (1684) near Bordentown to Philadelphia in
the 1720s and 1730s and constituted the first generation of the Philadelphia Biddle family.
</item 11>

<item 12>
Frankie Darro
Frankie Darro (born Frank Johnson, Jr.

 December 22, 1917 – December 25, 1976) was an American actor and later in his career a stuntman.

 He began his career as a child actor in silent films, progressed to lead roles and co-starring roles in adventure, western, dramatic, and comedy films, and
later became a character actor and voice-over artist.

 He is known for his role as Lampwick, the unlucky boy turned into a donkey in Walt Disney's 2nd animated feature, "Pinocchio", which was originally released in
February 1940.
</item 12>

<item 13>
Lowell Sherman
Lowell J. Sherman (October 11, 1885 – December 28, 1934) was an American actor and film director.

 At a time when it was highly unusual, he was both the actor and director on several films in the early 1930s, before completely transitioning to the role of
director.

 At the height of his career, after scoring huge successes with his direction of the films "She Done Him Wrong" and "Morning Glory" (which starred Mae West and
won her first Academy Award for Katharine Hepburn respectively), he succumbed to pneumonia after a brief illness.
</item 13>

<item 14>
Paul Seelig
Paul Seelig (5 October 1900 – June 1931) was a Swedish actor.

 He appeared in about 15 roles in films 1913 and 1931.

 His film debut was in Mauritz Stiller's film "En pojke i livets strid" in 1913, when he was thirteen years old.
</item 14>

<item 15>
John Steiner
John Steiner (born 7 January 1941 in Chester, Cheshire) is an English actor.

 Tall, thin and gaunt, Steiner attended the Royal Academy of Dramatic Arts and worked for a few years at the BBC.

 Steiner featured in a lead role in a television production of "Design for Living" by Noël Coward.

 Later he found further work primarily in films including "Marat/Sade" (1967), and the original "Bedazzled" (1967) with Peter Cook and Dudley Moore.

 In 1969, Steiner was hired to play a part in the spaghetti western "Tepepa", and also appeared opposite Franco Nero in "White Fang", directed by Lucio Fulci.
</item 15>

<item 16>
Millard Webb
Millard Webb (6 December 1893 – 21 April 1935), was an American screenwriter and director.

 He directed 20 films between 1920 and 1933.

 His best-known film is the 1926 silent John Barrymore adventure "The Sea Beast" costarring Dolores Costello.

 Webb also directed the early sound Florenz Ziegfeld produced talkie "Glorifying the American Girl" released by Paramount in 1929.

 His active years were from 1916 to 1933.
</item 16>

<item 17>
Sam Taylor (director)
Sam Taylor (August 13, 1895, New York City – March 6, 1958, Santa Monica) was a film director, screenwriter, and producer, most active in the silent film era.

 Taylor is best known for his comedic directorial work with Harold Lloyd and Mary Pickford, and also later worked with Laurel and Hardy.
</item 17>

<item 18>
Harry Sweet
Harry Sweet (October 2, 1901 – June 18, 1933) was an American actor, director and screenwriter.

 He appeared in 57 films between 1919 and 1932.

 He also directed 54 films between 1920 and 1933, including one Harry Langdon short, two of the Tay Garnett- penned comedies Stan Laurel made for Joe Rock, and
fifteen of the earliest entries in the Edgar Kennedy "Average Man" series.
</item 18>

<item 19>
Charles J. Biddle (aviator)
Major Charles John Biddle (13 May 1890 – 22 March 1972) was an American aviator, attorney, and author.

 He was a flying ace during World War I.

 Postwar, he launched a career in law and wrote his memoirs.
</item 19>

<item 20>
Tommy Atkins (director)
Tommy Atkins was an American director of the silent and early sound film eras.

 Born on July 18, 1887 in Springfield, Massachusetts, he would make his entrance into the film industry as the assistant director to Ralph Ince on the 1920
silent film, "Out of the Snows".

 It would be another eight years before he would make another film, again as assistant director, this time for FBO Pictures, on another silent film, "Crooks
Can't Win".

 He'd work as the assistant director on another sixteen films between 1928 and 1934, the most notable of which would be 1933's "Morning Glory", directed by
Lowell Sherman and starring Katharine Hepburn and Douglas Fairbanks Jr..

 In 1934 he would be given the chance to helm his first picture, "The Silver Streak", which was one of the top money-makers for RKO Pictures that year.

 He would only direct two more films, the second of which, "Hi, Gaucho!

", he would also write the story for.
</item 20>
=== END ITEM id=8e26d415d4f0e604 ===

=== ITEM id=fa5d71367678187a ===
Gold sentences and facts:
Sentence 0: Buried Country is a highly regarded documentary film, book and soundtrack album and now also a stageshow as well.
  Fact 0.0: Buried Country is a highly regarded documentary film
  Fact 0.1: Buried Country is a highly regarded book
  Fact 0.2: Buried Country is a highly regarded soundtrack album
  Fact 0.3: Buried Country is now also a stageshow
Sentence 1: South of the Border is a 2009 American documentary film directed by Oliver Stone.
  Fact 1.0: South of the Border is a documentary film
  Fact 1.1: South of the Border is American
  Fact 1.2: South of the Border is from 2009
  Fact 1.3: South of the Border was directed by Oliver Stone

Retrieved items:
<item 1>
In the Shadow of the Palms
In the Shadow of the Palms (2005) is a documentary produced and directed by the Australian filmmaker Wayne Coles-Janess.

 He filmed it in Iraq prior to, during and after the fall of Saddam Hussein after the United States invasion of 2003.

 An Arab-language film, it documents the changes in Iraqi society and the lives of ordinary Iraqis by focusing on a cross-section of individuals.
</item 1>

<item 2>
From the Sea to the Land Beyond
From The Sea to the Land Beyond: Britain's Coast on Film is a documentary feature film directed by Penny Woolcock, with an original soundtrack by British
indie-rock band British Sea Power.

 The project was originally produced by Crossover and Sheffield Doc/Fest as part of The Space project from the BBC and the Arts Council England.

 The film was edited by Alex Fry.
</item 2>

<item 3>
Cinema of Uruguay
The cinema of Uruguay has a role in the culture of Uruguay and is a part of Latin American cinema.

 Since the late 1990s, the Uruguayan cinema undergoes a process of evolution, during which its films have received positive reviews and been internationally
recognized.

 Over 120 films, fictions and non-fictions, have been produced since then.
</item 3>

<item 4>
South of the Border (2009 film)
South of the Border is a 2009 American documentary film directed by Oliver Stone.

 The documentary premiered at the 2009 Venice Film Festival.

 Writer for the project Tariq Ali calls the documentary "a political road movie".

 Stone stated that he hopes the film will help people better understand a leader who is wrongly ridiculed "as a strongman, as a buffoon, as a clown."
</item 4>

<item 5>
Lonely Planet (play)
Lonely Planet is a two character play written by Steven Dietz.

 The play tells the story of Jody and Carl, two gay men who live in an unnamed American city.

 The play was written during the midst of the AIDS epidemic, which is the central focus of the story, though ultimately the play sends the message that one
should pay attention to the world around them and realize its problems rather than shun it.

 The play heavily references the Eugène Ionesco comedy "The Chairs".
</item 5>

<item 6>
The Colleen Bawn
The Colleen Bawn, or The Brides of Garryowen is a melodramatic play written by Irish playwright Dion Boucicault.

 It was first performed at Miss Laura Keene's Theatre, New York, on 27 March 1860 with Laura Keene playing Anne Chute and Boucicault playing Myles na Coppaleen.

 It was most recently performed in Dublin at the Project Arts Centre in July and August 2010.

 Several film versions have also been made.
</item 6>

<item 7>
Plain Clothes Theatre Productions
Plain Clothes Theatre Productions is a Bristol-based theatre company producing contemporary plays from around the globe.

 Formed in 2003 by artistic director Sam Berger, the company has produced work in London, Bristol, Cheltenham, Toronto and Vancouver.

 Their work has included plays by Joe Orton, Laura Wade and David Mamet, and their style is based around the teachings of American acting coach Sanford Meisner.
</item 7>

<item 8>
Marisha Chamberlin
Marisha Anne Chamberlain (born January 6, 1952) is an American writer.

 Her most recent work, the libretto for "Mortals & Angels", a collaboration with American composer Carol Barnett, premiered at Carnegie Hall in 2016, a
companion piece to their widely produced collaborative piece, "The World Beloved: A Bluegrass Mass".

 Her stage plays, both original works and adaptations are widely produced.

 Her debut novel, "The Rose Variations", was published by Soho Press in 2009.

 Her play, "Scheherazade", won the Dramatists Guild/CBS National Award, and in her screenplay version, played on public television across the country, and was
screened at the British Film Institute Festival in the category of Best of American Public Television.
</item 8>

<item 9>
Marc Blitzstein
Blitzstein also composed music for films, such as "Surf and Seaweed" (1931) and "The Spanish Earth" (1937), and he contributed two songs to the original 1960
production of Hellman's play "Toys in the Attic".
</item 9>

<item 10>
The Last Mile (play)
The Last Mile is a Broadway play by John Wexley that ran for 289 performances from February 13, 1930 to October 1930 at the Sam H. Harris Theatre.

 It was produced by Herman Shumlin and staged by Chester Erskine.

 It is set in the death row wing of a prison.

 The lead role of John "Killer" Mears was first played by Spencer Tracy, and it was the role that bought him to the attention of Hollywood.

 It was later played for a time by Clark Gable.

 The play was adapted into a 1932 film starring Preston Foster and into a 1959 film starring Mickey Rooney.
</item 10>

<item 11>
On Broadway: Act One – October 28th, 1987
On Broadway: Act One – October 28th, 1987 is a three-CD live album by the Jerry Garcia Band and the Jerry Garcia Acoustic Band, two music groups led by Grateful
Dead guitarist and singer Jerry Garcia.

 It contains three complete sets of music, recorded at the Lunt-Fontanne Theatre in New York City on October 28, 1987.

 It was released by ATO Records on June 23, 2015.
</item 11>

<item 12>
Station to Station (film)
Station to Station is the 2014 film of Doug Aitken's 2013 "Nomadic Happening", the film is made up of 62 one-minute films.

 It was distributed internationally in 2015 following its release at the Sundance Film Festival.
</item 12>

<item 13>
Bruce Rowland
Bruce Rowland (born May 9, 1942 in Melbourne) is a well-known Australian composer.

 He composed the soundtrack for the 1982 movie "The Man from Snowy River", as well as the soundtrack for its 1988 sequel "The Man from Snowy River II" (which
has the United States title of "Return to Snowy River", and the United Kingdom title of "The Untamed").

 Both films were based on Banjo Paterson's poem The Man from Snowy River.

 His other film scores include "Now and Forever" (1983), "Phar Lap" (1983), "Bushfire Moon" (1987), "Cheetah" (1989), "Weekend with Kate" (1990), "Gross
Misconduct" (1993), "Andre" (1994), "Lightning Jack" (1994), "Zeus and Roxanne" (1997) and the TV movie "" (1997).
</item 13>

<item 14>
The Country Girl (1954 film)
The Country Girl is a 1954 American drama film directed by George Seaton and starring Bing Crosby, Grace Kelly, and William Holden.

 Adapted by George Seaton from Clifford Odets' 1950 play of the same name, the film is about an alcoholic has-been actor struggling with the one last chance
he's been given to resurrect his career.

 Seaton won the Academy Award for Best Writing, Adapted Screenplay.

 It was entered in the 1955 Cannes Film Festival.
</item 14>

<item 15>
Simon Bent
Simon Bent is a British screenwriter and playwright, notable for work including BBC TV drama "" (2006), the screenplay for the feature film "Christie Malry's
Own Double-Entry" (2000), and the Joe Orton biographical play "Prick Up Your Ears" based on John Lahr's book.
</item 15>

<item 16>
In Country
In Country is a 1989 American drama film produced and directed by Norman Jewison, starring Bruce Willis and Emily Lloyd.

 The screenplay by Frank Pierson and Cynthia Cidre was based on the novel by Bobbie Ann Mason.

 The original music score was composed by James Horner.

 Willis earned a best supporting actor Golden Globe nomination for his role.
</item 16>

<item 17>
What the Butler Saw (play)
What the Butler Saw is a farce written by the English playwright Joe Orton.

 It was premièred at the Queen's Theatre in London on 5 March 1969.

 It was Orton's final play and the second to be performed after his death, following "Funeral Games" in 1968.
</item 17>

<item 18>
No eres tú, soy yo
No eres tú, soy yo (English: It's not you, it's me ) is a 2010 Mexican romantic comedy directed by Alejandro Springall starring Eugenio Derbez, Alejandra Barros
and Martina García and based on the Argentinean film "No sos vos, soy yo" (2004), written by Juan Taratuto.

 It was produced by Matthias Eherenberg and filmed in Mexico City.
</item 18>

<item 19>
Buried Country
Buried Country is a highly regarded documentary film, book and soundtrack album and now also a stageshow as well.

 It is a prosopography, created by noted writer Clinton Walker, that tells the story of Australian country music in the Aboriginal community by focussing on the
genre's most important stars.
</item 19>

<item 20>
Big Fish (musical)
Big Fish is a musical with music and lyrics by Andrew Lippa and a book by John August.

 It is based on Daniel Wallace’s 1998 novel, "", and the 2003 film "Big Fish" written by August and directed by Tim Burton.
</item 20>
=== END ITEM id=fa5d71367678187a ===
